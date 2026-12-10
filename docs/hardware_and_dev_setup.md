# Dual-Machine Hardware & Development Setup

This project is actively developed and trained across two target machines:

1. **Linux KVM VM (Headless Compute):** 6 CPU cores (AMD EPYC, x86_64, AVX2), ~11–12 GB RAM, CPU-only.
2. **MacBook Pro M4 Pro (Local Dev & Viewer):** Apple Silicon (arm64), 24 GB unified memory, Metal (MPS) GPU + native display.

---

## 1. Environment & Dependency Sync

Both machines use `uv` with Python 3.12 (`requires-python = ">=3.12,<3.13"` in `pyproject.toml`):

```bash
# Install runtime + dev tools (pytest, ruff)
uv sync --extra dev

# Verify unit tests & lint (note: OpenGL test in test_demo_3d.py requires a display/EGL)
uv run --extra dev pytest tests/ -v
uv run --extra dev ruff check ackermann_follow scripts tests
```

Syncing via Git keeps code, `configs/*.yaml`, `docs/*.md`, and `uv.lock` aligned across x86_64 Linux and arm64 macOS without committing `.venv/`, `outputs/`, or local logs.

---

## 2. Recommended Runtime Settings & Measured Throughput

### A. Linux VM (6 CPU Cores, ~11 GB RAM, Headless)

* **Device:** `cpu` (automatically chosen by `select_device("auto")`).
* **Parallel Envs (`--num-envs`):** Use `6` with `--vec-env async --torch-threads 2` for `gru_ppo`, data collection, and online `hjepa_tdmpc2`.
* **Measured VM Throughput & Memory Footprint:**
  * **Multi-Quality Data Collection (`280k` steps, `float16` sharded):** `~285–585 SPS` (`~10–15 min` total), **`~126 MB`** on disk (`~550 MB` RAM when loaded).
  * **Recurrent `gru_ppo` Training (`6` async envs):** `~155–230 SPS`, `~1.5–2.5 GB` RSS (`307k` fine-tune in `~30 min`).
  * **Offline `hjepa_tdmpc2` Pretraining (`B=64, H=20`):** `~77–204 SPS` (`~0.31 s/grad step`, `4,800` grad steps + 4 evals in `~115 min`, `~1.5 GB` RSS).
  * **Offline-to-Online `hjepa_tdmpc2` (`6` async envs, `64×2` rollout MPPI):** `~13–15 SPS` (`123k` online steps in `~160 min`, `~3 GB` RSS).
* **CPU Eval Tip:** Periodic 7-stage MPPI evaluation runs `~40 s/episode` on CPU (`128 × 3` MPPI). Use `--eval-episodes 1 --eval-freq 115200` during offline runs and `--eval-freq 40960` during online runs so evaluation doesn't dominate wall-clock time.
* **Headless MuJoCo:** `mujoco.mj_multiRay` runs purely on CPU geometry and requires no OpenGL context. `scripts/record_video.py` (`--backend auto`) and `scripts/record_custom_scenarios.py` fall back to the PIL top-down renderer automatically when headless.

Example VM commands:
```bash
# 1. Collect 280k mixed-quality 1.00m dataset (~126 MB)
uv run python scripts/collect_data.py --config configs/data_collection.yaml

# 2. Offline pretrain H-JEPA + TD-MPC2 (stabilized with AWR-TD3+BC + CQL-lite)
uv run python scripts/train.py \
  --algo hjepa_tdmpc2 \
  --dataset outputs/datasets/ackbot_7stage_1m_mixed_280k \
  --bc-coef 0.50 --cql-coef 0.05 \
  --start-stage 7 --total-steps 460800 \
  --eval-freq 115200 --eval-episodes 1 \
  --exp-name vm_hjepa_1m_offline --device cpu

# 3. Offline-to-online fine-tuning (50/50 mixed replay)
uv run python scripts/train.py \
  --algo hjepa_tdmpc2 \
  --warm-start outputs/experiments/<offline_run>/checkpoints/best_model.pt \
  --preload-dataset outputs/datasets/ackbot_7stage_1m_mixed_280k \
  --offline-ratio 0.50 --wm-pretrain-steps 0 --bc-coef 0.25 --cql-coef 0.0 \
  --start-stage 7 --num-envs 6 --vec-env async --torch-threads 2 \
  --total-steps 122880 --eval-freq 40960 --eval-episodes 1 \
  --exp-name vm_hjepa_1m_o2o --device cpu

# 4. Benchmark all 7 stages (both Policy Prior and Hierarchical MPPI)
uv run python scripts/eval_policy.py --checkpoint <best_model.pt> --all-stages --episodes 3 --no-planner --device cpu
uv run python scripts/eval_policy.py --checkpoint <best_model.pt> --all-stages --episodes 3 --device cpu
```

---

### B. MacBook Pro M4 Pro (24 GB Unified Memory, Apple Silicon)

* **Vectorized Envs:** `engine/vec_env.py` uses a top-level picklable `_EnvFactory` and `AsyncVectorEnv(..., context="spawn")`, which is required on macOS (`fork` is unsafe with Accelerate/Objective-C/Metal).
* **CPU vs. MPS (`--device cpu` vs. `--device mps`):**
  * During **small-batch PPO rollouts**, CPU often avoids MPS synchronization overhead.
  * During **H-JEPA + TD-MPC2 updates** (`B=64, H=20`) and **batched MPPI rollouts** (`num_envs × 64..128` trajectories), benchmark `--device mps` vs. `--device cpu` locally.
* **Interactive 3D Demo & Viewer:**
  ```bash
  # Live OpenGL 3D demo & playable WASD human game (works with normal python)
  uv run python scripts/demo_3d.py --checkpoint <best_model.pt> --stage 7

  # Native MuJoCo passive viewer (requires mjpython on macOS)
  uv run mjpython scripts/eval_policy.py --checkpoint <best_model.pt> --stage 7 --episodes 3 --render
  ```

---

## 3. Output Layout & Monitoring

Training runs write artifacts to `outputs/experiments/exp_<timestamp>_<exp_name>/`:
* `checkpoints/`: `best_model.pt`, `graduated_stage_<k>.pt`, `latest_model.pt`
* `logs/`: `train.log`, `metrics.csv`
* `tensorboard/`: TensorBoard event files (including `losses/jepa_pred_lo`, `losses/jepa_pred_hi`, `losses/sigreg_*`, `losses/bc_loss`, `losses/cql_loss`, `eval_stage/*`)

Datasets write to `outputs/datasets/<name>/`:
* `manifest.json`, `shard_000.npz`.., and `dataset_report.json`

View TensorBoard on either machine (or tunnel port `6006` from the VM via `ssh -L 6006:localhost:6006 <vm>`):
```bash
uv run tensorboard --logdir outputs/experiments
```
