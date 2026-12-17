# Ackermann Follow (MuJoCo)

Clean MuJoCo-native workspace for 4-wheel Ackermann target following (`1.00 m` goal distance) with modular RL & World-Model algorithms (`gru_ppo`, `lewm`, `lewm_rl_modelfree`, `lewm_tdmpc2`) over a `400-D` sensor input (`64` front camera depth rays + `64` RGB-D target-detection mask rays + `270` planar LiDAR rays (`[-135°, +135°]`) + `2` proprioception states).

## Directory Structure

```text
ackermann_follow/
├── spec.txt                        # Canonical physical & sensor specifications
├── docs/
│   ├── experiment_log.md           # Chronological log of designs, bugs, fixes & benchmarks (latest first)
│   ├── architecture.md             # 400-D contract, SpatialSensorEncoder, PPO & LeWM JEPA architecture
│   ├── hardware_and_dev_setup.md   # Linux VM (6c/11GB) & MacBook Pro M4 Pro (24GB) guide + throughput
│   └── mujoco_env_roadmap.md       # Interface contract, MJCF & 7-stage reward/replay spec
├── configs/
│   ├── robot_params.yaml           # Chassis, Ackermann steering, camera, LiDAR & 1.00m goal distance
│   ├── curriculum.yaml             # Shared 7-stage curriculum thresholds & replay ratio
│   ├── data_collection.yaml        # Multi-quality 4-tier 280k dataset config (incl. wall-contact physics)
│   ├── ppo_follow.yaml             # Legacy PPO config (still supported by train_ppo.py)
│   └── algos/                      # Per-algorithm configs (gru_ppo, lewm, lewm_rl_modelfree, lewm_tdmpc2)
├── ackermann_follow/
│   ├── config.py                   # RobotConfig, CPU thread guard & select_device()
│   ├── assets/ackbot.xml           # MuJoCo MJCF model (AckBot, human walker, 7-stage arenas)
│   ├── envs/                       # AckermannFollow-v0 & BipedalHumanTarget
│   ├── models/                     # SpatialSensorEncoder, heads, & world_models/lewm_jepa.py
│   ├── planners/                   # Batched MPPIPlanner in JEPA latent space
│   ├── buffers/                    # RolloutBuffer, sharded float16 SequenceReplayBuffer & MixedReplaySampler
│   ├── algos/                      # BaseAgent, registry, gru_ppo, lewm, lewm_rl_modelfree, lewm_tdmpc2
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
    └── test_data_and_pretrain_lewm.py  # Sharded float16 replay, wall-contact collection, offline LeWM & warm-start PPO tests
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

# Arm 1: Baseline GRU-PPO (from scratch, 270° LiDAR, 1.00 m goal)
uv run python scripts/train.py --algo gru_ppo --exp-name m4_270_gru_ppo --device auto --vec-env async --num-envs 8

# Arm 2: Online LeWM + GRU-PPO (from scratch)
uv run python scripts/train.py --algo lewm_rl_modelfree --exp-name m4_270_lewm_ppo --device auto --vec-env async --num-envs 8

# Collect stage-balanced, mixed-quality 7-stage dataset (with non-terminating exploratory wall contact)
uv run python scripts/collect_data.py --config configs/data_collection.yaml --preset smoke
uv run python scripts/collect_data.py --config configs/data_collection.yaml

# Arm 3: Pretrain LeWM offline -> warm-start PPO (fine-tuned or --freeze-wm)
uv run python scripts/train.py \
  --algo lewm \
  --dataset outputs/datasets/ackbot_7stage_1m_270_mixed_280k \
  --start-stage 7 --total-steps 400000 --eval-freq 100000 --eval-episodes 1 \
  --exp-name m4_270_lewm_pretrain --device auto

uv run python scripts/train.py \
  --algo lewm_rl_modelfree \
  --warm-start-wm outputs/experiments/<lewm_pretrain>/checkpoints/latest_model.pt \
  --exp-name m4_270_lewm_pretrained_ppo --device auto --vec-env async --num-envs 8

# Optional TD-MPC2 (Flat LeWM + MPPI)
uv run python scripts/train.py --algo lewm_tdmpc2 --exp-name m4_270_tdmpc2 --device auto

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
