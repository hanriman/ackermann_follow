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
* **Parallel Envs (`--num-envs`):** Use `6` on Linux VM (and `8` on Apple M4 Pro) with `--vec-env async --torch-threads 2` for `gru_ppo`, `lewm_rl_modelfree`, and data collection.
* **Measured VM Throughput & Memory Footprint:**
  * **Multi-Quality Data Collection (`280k` steps, `float16` sharded):** `~285–585 SPS` (`~10–15 min` total), **`~105–126 MB`** on disk.
  * **Recurrent `gru_ppo` / `lewm_rl_modelfree` (`6` async envs, `2.4M` steps):** `~140–195 SPS`, `~1.5–2.5 GB` RSS (`~3.4–4.7 hr` on Linux VM, `~25–29 min` on Apple M4 Pro).
* **CPU Eval Tip:** For fast check-ins, use `--eval-episodes 3 --eval-freq 73728` during online PPO runs and `--eval-episodes 1 --eval-freq 100000` during offline `lewm` MPPI pretraining.
* **Headless MuJoCo:** `mujoco.mj_multiRay` runs purely on CPU geometry and requires no OpenGL context. `scripts/record_video.py` (`--backend auto`) and `scripts/record_custom_scenarios.py` fall back to the PIL top-down renderer automatically when headless.

Example 3-Arm + Pretrained LeWM commands (`270°` LiDAR, `1.00 m` goal):
```bash
# Arm 1: Baseline gru_ppo (from scratch, 2.4M steps)
uv run python scripts/train.py \
  --algo gru_ppo --start-stage 1 --total-steps 2400000 \
  --num-envs 6 --vec-env async --torch-threads 2 --device cpu \
  --eval-freq 73728 --eval-episodes 3 --seed 42 --exp-name vm_270_gru_ppo_s42

# Arm 2: Online LeWM + GRU-PPO (from scratch, 2.4M steps)
uv run python scripts/train.py \
  --algo lewm_rl_modelfree --start-stage 1 --total-steps 2400000 \
  --num-envs 6 --vec-env async --torch-threads 2 --device cpu \
  --eval-freq 73728 --eval-episodes 3 --seed 42 --exp-name vm_270_lewm_ppo_s42

# Collect 280k mixed-quality 270-deg dataset (update configs/data_collection.yaml with Arm 1 run)
uv run python scripts/collect_data.py --config configs/data_collection.yaml

# Pretrain LeWM world model offline on dataset (use --device mps on M4 Pro, --device cpu on VM)
uv run python scripts/train.py \
  --algo lewm \
  --dataset outputs/datasets/ackbot_7stage_1m_270_mixed_280k \
  --start-stage 7 --total-steps 400000 \
  --eval-freq 100000 --eval-episodes 1 \
  --exp-name vm_270_lewm_pretrain --device cpu

# Arm 3: Pretrained LeWM -> PPO fine-tuning (add --freeze-wm to ablate frozen encoder)
uv run python scripts/train.py \
  --algo lewm_rl_modelfree \
  --warm-start-wm outputs/experiments/<lewm_pretrain>/checkpoints/latest_model.pt \
  --start-stage 1 --total-steps 2400000 \
  --num-envs 6 --vec-env async --torch-threads 2 --device cpu \
  --eval-freq 73728 --eval-episodes 3 --seed 42 --exp-name vm_270_lewm_pretrained_ppo_s42

# Standardized held-out comparison across all completed runs
uv run python scripts/compare_runs.py \
  --runs outputs/experiments/exp_* --checkpoints best_model.pt latest_model.pt --episodes 10 --device cpu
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
