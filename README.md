# Ackermann Follow (MuJoCo)

Clean MuJoCo-native workspace for 4-wheel Ackermann target following (`1.00 m` goal distance) with modular RL & World-Model algorithms (`gru_ppo`, `hjepa_gru_ppo`, `lewm`, `lewm_rl_modelfree`, `lewm_tdmpc2`, `hjepa_tdmpc2`) over a `490-D` sensor input (`64` front camera depth rays + `64` RGB-D target-detection mask rays + `360` planar LiDAR rays + `2` proprioception states).

## Directory Structure

```text
ackermann_follow/
├── spec.txt                        # Canonical physical & sensor specifications
├── docs/
│   ├── experiment_log.md           # Chronological log of designs, bugs, fixes & benchmarks (latest first)
│   ├── architecture.md             # 490-D contract, SpatialSensorEncoder, PPO, LeWM & H-JEPA + TD-MPC2
│   ├── hardware_and_dev_setup.md   # Linux VM (6c/11GB) & MacBook Pro M4 Pro (24GB) guide + throughput
│   └── mujoco_env_roadmap.md       # Interface contract, MJCF & 7-stage reward/replay spec
├── configs/
│   ├── robot_params.yaml           # Chassis, Ackermann steering, camera, LiDAR & 1.00m goal distance
│   ├── curriculum.yaml             # Shared 7-stage curriculum thresholds & replay ratio
│   ├── data_collection.yaml        # Multi-quality 4-tier 280k 7-stage dataset collection config
│   ├── ppo_follow.yaml             # Legacy PPO config (still supported by train_ppo.py)
│   └── algos/                      # Per-algorithm configs (gru_ppo, hjepa_gru_ppo, lewm, lewm_rl_modelfree, lewm_tdmpc2, hjepa_tdmpc2)
├── ackermann_follow/
│   ├── config.py                   # RobotConfig, CPU thread guard & select_device()
│   ├── assets/ackbot.xml           # MuJoCo MJCF model (AckBot, human walker, 7-stage arenas)
│   ├── envs/                       # AckermannFollow-v0 & BipedalHumanTarget
│   ├── models/                     # SpatialSensorEncoder, heads, & world_models/(lewm_jepa.py, hjepa.py)
│   ├── planners/                   # Batched MPPI & dual-budget HierarchicalMPPIPlanner
│   ├── buffers/                    # RolloutBuffer, sharded float16 SequenceReplayBuffer & MixedReplaySampler
│   ├── algos/                      # BaseAgent, registry, gru_ppo, hjepa_gru_ppo, lewm, lewm_rl_modelfree, lewm_tdmpc2, hjepa_tdmpc2
│   ├── engine/                     # Shared vec_env, curriculum, runner (on/off-policy/offline/O2O), evaluator, logging
│   └── ppo/                        # Backward-compatible ActorCritic & RolloutBuffer shims
├── scripts/
│   ├── train.py                    # Unified multi-algo trainer (on-policy, offline --dataset, O2O --preload-dataset)
│   ├── train_ppo.py                # Backward-compatible PPO trainer
│   ├── collect_data.py             # Stage-balanced multi-quality sharded dataset collector + report
│   ├── eval_policy.py              # Deterministic evaluator (--all-stages, --stages, --spawn-mode, --no-planner, --render)
│   ├── compare_runs.py             # Multi-arm curriculum graduation & Mixed/Front/Lost Markdown benchmark comparator
│   ├── demo_3d.py                  # Interactive 3D demo show & playable WASD human-target game
│   ├── record_video.py             # Sequential MP4 recorder (Stages 1..7)
│   └── record_custom_scenarios.py  # Custom edge-case showcase recorder (5 scenarios)
└── tests/
    ├── test_ppo.py                 # Policy, TanhNormal & recurrent GAE/buffer unit tests
    ├── test_config_and_target.py   # RobotConfig, BipedalHumanTarget & spawn-pickle tests
    ├── test_env.py                 # MuJoCo MJCF, ray ordering, Ackermann & AsyncVectorEnv tests
    ├── test_demo_3d.py             # 3D demo, human WASD wall sliding & live recording tests
    ├── test_modular_algos.py       # Encoders, SequenceReplay, LeWM-JEPA, MPPI & multi-algo tests
    └── test_hjepa_and_data.py      # Sharded float16 replay, H-JEPA, conservatism, Hierarchical MPPI & O2O tests
```

## 7-Stage Curriculum

1. **Stage 1 — Free Obstacle:** Open `16 m × 16 m` arena with randomized spawns, `25%` behind-car lost starts, pauses, speed shifts, and sudden reversals.
2. **Stage 2 — Straight Corridor (No Turnaround):** `2.40 m` corridor with center, left-wall, and right-wall target walking paths.
3. **Stage 3 — L-Turn Outside Corridor:** Open-outer L-wall (`s3_lwall_a/b`) with far pre-corner spawns (`1.4–4.5 m`) and fast target escapes around the blind corner.
4. **Stage 4 — L-Turn Inside Corridor:** Closed `2.0 m` 90° corridor with lane offsets, far spawns, and sudden reversals.
5. **Stage 5 — Dead-End Turnaround (Wall-Hug):** `2.40 m` dead-end road where the target hugs the left or right wall, turns `180°`, and walks past the robot.
6. **Stage 6 — Dead-End Turnaround (Middle Walk):** `2.40 m` dead-end road where the target walks down the center (`y ≈ 0`), forcing the robot to yield and K-turn.
7. **Stage 7 — L-Turn → Dead-End:** Combined open approach → L-turn → dead-end wing → `180°` exit.

## Documentation

* [Experiment & Engineering Log (Latest First)](docs/experiment_log.md)
* [Architecture & Sensor Contract](docs/architecture.md)
* [Dual-Machine Hardware & Dev Setup (VM 6c/11GB & M4 Pro 24GB)](docs/hardware_and_dev_setup.md)
* [MuJoCo Environment Roadmap](docs/mujoco_env_roadmap.md)

## Quickstart

```bash
# Install dependencies & verify unit tests + lint
uv sync --extra dev
uv run --extra dev pytest tests/ -v
uv run --extra dev ruff check ackermann_follow scripts tests

# Train with unified multi-algorithm runner
uv run python scripts/train.py --algo gru_ppo --exp-name m4_ppo --device auto --vec-env async --num-envs 8
uv run python scripts/train.py --algo hjepa_gru_ppo --exp-name m4_hjepa_ppo --device auto --vec-env async --num-envs 6
uv run python scripts/train.py --algo lewm --exp-name m4_lewm --device auto
uv run python scripts/train.py --algo lewm_rl_modelfree --exp-name m4_lewm_ppo --device auto
uv run python scripts/train.py --algo lewm_tdmpc2 --exp-name m4_tdmpc2 --device auto
uv run python scripts/train.py --algo hjepa_tdmpc2 --exp-name m4_hjepa_tdmpc2 --device auto

# Collect stage-balanced, mixed-quality 7-stage dataset (sharded float16 + dataset_report.json)
uv run python scripts/collect_data.py --config configs/data_collection.yaml --preset smoke
uv run python scripts/collect_data.py --config configs/data_collection.yaml

# Offline pretrain & offline-to-online fine-tune H-JEPA + TD-MPC2 (1.00 m goal)
uv run python scripts/train.py \
  --algo hjepa_tdmpc2 \
  --dataset outputs/datasets/ackbot_7stage_1m_mixed_280k \
  --bc-coef 0.50 --cql-coef 0.05 \
  --start-stage 7 --total-steps 460800 --eval-freq 115200 --eval-episodes 1 \
  --exp-name hjepa_1m_offline --device auto

uv run python scripts/train.py \
  --algo hjepa_tdmpc2 \
  --warm-start outputs/experiments/<offline_run>/checkpoints/best_model.pt \
  --preload-dataset outputs/datasets/ackbot_7stage_1m_mixed_280k \
  --offline-ratio 0.50 --wm-pretrain-steps 0 --bc-coef 0.25 --cql-coef 0.0 \
  --start-stage 7 --vec-env async --num-envs 6 --eval-episodes 1 \
  --exp-name hjepa_1m_o2o --device auto

# Evaluate all 7 stages on held-out seed=5000 (Mixed / Front-Only / Target-Lost / Noisy Sensors / --no-planner)
uv run python scripts/eval_policy.py --checkpoint <path/to/best_model.pt> --all-stages --episodes 10
uv run python scripts/eval_policy.py --checkpoint <path/to/best_model.pt> --all-stages --spawn-mode front --episodes 10
uv run python scripts/eval_policy.py --checkpoint <path/to/best_model.pt> --stages 1 5 6 --spawn-mode lost --episodes 10
uv run python scripts/eval_policy.py --checkpoint <path/to/best_model.pt> --all-stages --sensor-noise --episodes 10
uv run python scripts/eval_policy.py --checkpoint <path/to/best_model.pt> --all-stages --episodes 3 --no-planner
uv run mjpython scripts/eval_policy.py --checkpoint <path/to/best_model.pt> --stage 7 --render

# Compare multiple runs (curriculum graduation speed + held-out Mixed / Front / Lost tables)
uv run python scripts/compare_runs.py --runs outputs/experiments/exp_* --checkpoints best_model.pt latest_model.pt --episodes 10

# Launch 3D Demo Show (choose Auto showcase or WASD Human Game Control)
uv run python scripts/demo_3d.py
uv run python scripts/demo_3d.py --mode human --stage 7
uv run python scripts/demo_3d.py --record outputs/video/ackbot_3d_demo.mp4 --stages 1 3 5 7

# Record evaluation & custom scenario showcase MP4s
uv run python scripts/record_video.py --checkpoint <path/to/best_model.pt> --stages 1 2 3 4 5 6 7
uv run python scripts/record_custom_scenarios.py --checkpoint <path/to/best_model.pt> --output outputs/video/ackbot_custom_scenarios.mp4
```
