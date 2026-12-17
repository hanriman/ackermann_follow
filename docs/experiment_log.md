# AckBot Experiment & Engineering Log

Reverse-chronological record (**latest at the top**) of all architectural designs, engineering choices, bugs encountered, fixes applied, datasets collected, and quantitative benchmark results for `ackermann_follow`.

---

## 2026-12-17 — Clean `270°` LiDAR (`400-D`) Reset, Non-Terminating Wall-Contact Pretraining, & H-JEPA Removal

- **Motivation:** Following supervisor feedback (`360°` rear LiDAR leaks behind-car target bearing instead of testing genuine POMDP memory/recovery) and the post-fix M4 Pro results below (where flat `lewm_rl_modelfree` decisively beat both `gru_ppo` and `hjepa_gru_ppo` on Target-Lost Recovery at `3.3%` Coll), we reset all prior `360°`/`490-D` artifacts for a clean `270°` benchmark focused on **`gru_ppo` vs. Online `lewm_rl_modelfree` vs. Pretrained `lewm` (`--warm-start-wm`)**.
- **Design & Engineering Changes:**
  - **`270°` Planar LiDAR (`400-D` Contract):** Changed `configs/robot_params.yaml`, `spec.txt`, and `RobotConfig` to `fov_deg: 270.0`, `samples: 270` (`[-135°, +135°]` centered on `+X`, leaving a `90°` rear blind zone), shrinking obs to `400-D` (`64` depth + `64` mask + `270` LiDAR + `2` state).
  - **Non-Circular Encoder & Edge-Safe Noise:** Updated `SpatialSensorEncoder` (`encoders.py`) to use standard zero-padded `Conv1d` + `F.adaptive_max_pool1d(8)` for `< 360°` arcs (never wrapping `-135°` into `+135°`), and updated `_get_obs()` yaw-roll jitter to pad vacated edge rays with `lidar_range_max` instead of wrapping.
  - **Non-Terminating Wall-Contact Physics for `lewm` Pretraining:** Added `terminate_on_collision: bool = True` on `MuJoCoAckermannFollowEnv` + `set_terminate_on_collision()`, wired into `scripts/collect_data.py` and `configs/data_collection.yaml` (`exploratory_wall_physics`, `15%` weight, `terminate_on_collision: false`) so `lewm` learns multi-step rigid-wall contact invariance (*forward command against wall keeps car blocked without penetration*), while RL arms still terminate on collision.
  - **Codebase Streamlining & Pretraining Plumbing:** Removed `hjepa*` modules/configs/planner (`hjepa.py`, `hjepa_gru_ppo.py`, `hjepa_tdmpc2.py`, `HierarchicalMPPIPlanner`), added `stage_balanced: true` for offline `lewm` pretraining (`configs/algos/lewm.yaml`), strict-validated `load_world_model_weights()`, and added `--freeze-wm` / `--jepa-aux-coef` CLI overrides to `scripts/train.py`.

---

## Current Best Benchmarks (`360°` / `1.00 m` Legacy Archive, Held-Out `seed=5000`, 7 Stages × 10 Episodes = 70 Episodes)

Post-fix (`eb1cae9`) controlled runs trained sequentially on Apple M4 Pro (`24 GB` RAM, `seed=42`) and evaluated on disjoint held-out `seed=5000` (`episodes=10` per stage). All `outputs/` artifacts from pre-fix runs were wiped prior to these runs.

| Model / Variant | Run Dir | Mode | Mixed Return (S1–S7) | Front-Spawn Return | Target-Lost Return (S1,S5,S6) | Mixed MAE | Mixed FOV | Mixed Coll | Lost Coll |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`lewm_rl_modelfree` (`best_model`)** | `exp_20261214_190849_mac_1m_lewm_ppo_s42` | Model-free PPO + LeWM JEPA (`2.4M` steps) | `+1012.76` | `+1021.59` | **`+892.61`** | **`0.49 m`** | `84.3%` | `12.9%` | **`3.3%`** |
| **`gru_ppo` (`latest_model`)** | `exp_20261214_184305_mac_1m_gru_ppo_s42` | Model-free GRU PPO (`2.4M` steps) | **`+1024.94`** | **`+1095.64`** | `+490.72` | `0.52 m` | `85.7%` | `12.9%` | `30.0%` |
| **`gru_ppo` (`best_model`)** | `exp_20261214_184305_mac_1m_gru_ppo_s42` | Model-free GRU PPO (`2.4M` steps) | `+975.15` | `+1054.33` | `+406.06` | `0.49 m` | **`86.8%`** | `21.4%` | `40.0%` |
| **`hjepa_gru_ppo` (`best_model`)** | `exp_20261214_193831_mac_1m_hjepa_gru_ppo_s42` | Model-free GRU PPO + H-JEPA (`2.4M` steps) | `+969.75` | `+1026.20` | `+684.71` (`+713.53` latest) | `0.54 m` | `80.6%` | `15.7%` | `16.7%` (`6.7%` latest) |
| **`hjepa_tdmpc2` O2O (`best_model`)** | `exp_20261214_210110_mac_1m_hjepa_tdmpc2_o2o` | Policy Prior (`--no-planner`, `122.9k` O2O) | `+508.30` | `—` | `—` | `1.56 m` | `53.7%` | **`8.6%`** | `—` |
| **`hjepa_tdmpc2` O2O (`best_model`)** | `exp_20261214_210110_mac_1m_hjepa_tdmpc2_o2o` | Hierarchical MPPI (`122.9k` O2O) | `+408.23` | `+469.60` | `+33.07` | `1.85 m` | `42.6%` | `11.4%` | `16.7%` |
| **`hjepa_tdmpc2` Offline (`best_model`)** | `exp_20261214_202901_mac_1m_hjepa_tdmpc2_offline` | Policy Prior (`--no-planner`, `0` online) | `+411.20` | `—` | `—` | `1.57 m` | `55.0%` | `34.3%` | `—` |
| **`hjepa_tdmpc2` Offline (`best_model`)** | `exp_20261214_202901_mac_1m_hjepa_tdmpc2_offline` | Hierarchical MPPI (`0` online) | `+395.05` | `+403.95` | `+115.69` | `1.38 m` | `49.4%` | `17.1%` | `23.3%` |

---

## 2026-12-14 (Post-Fix Rerun) — Local Apple M4 Pro Controlled `1.00 m` Benchmark (`eb1cae9`)

### Hardware Calibration (Apple M4 Pro, 24 GB RAM)
- **PPO (`--vec-env async`):** `num_envs=8, torch-threads=2, device=cpu` gave `6743.7` rollout SPS (`829.8` total BPTT SPS on `hjepa_gru_ppo`, `886.0` on `gru_ppo`), outperforming `mps` (`1414.9` rollout SPS) and `num_envs=6` (`4444.3` rollout SPS).
- **Offline `hjepa_tdmpc2`:** `--device mps` ran `4.1×` faster per gradient update (`0.104 s/step` vs `0.429 s/step` CPU on `B=64, H=20`), completing `460,800` offline steps in `17m58s` and `122,880` O2O steps (`--num-envs 8 --vec-env async`) in `16m3s`.

### Track A: Controlled 3-Arm From-Scratch `1.00 m` PPO Benchmark (`2.4M` steps/arm, `seed=42`)
- **Curriculum Sample Efficiency (Steps to Unlock Stage):**
  - `gru_ppo` (`25m25s`, `1631` med SPS): `S2=368k`, `S3=1032k`, `S4=1216k`, `S5=1384k`, `S6=1515k`, `S7=1556k`.
  - `lewm_rl_modelfree` (`28m54s`, `1433` med SPS): `S2=483k`, `S3=827k`, `S4=937k`, `S5=1294k`, `S6=1372k`, **`S7=1421k`** (earliest Stage 7 graduation, `135k` steps ahead of `gru_ppo`).
  - `hjepa_gru_ppo` (`34m15s`, `1169` med SPS): `S2=442k`, `S3=786k`, `S4=1273k`, `S5=1462k`, `S6=1503k`, `S7=1548k`.
- **Clean Held-Out Evaluation (`seed=5000`, `episodes=10`/stage, `benchmark_mac_1m_ppo_clean.json`):**
  - **Mixed 7-Stage:** `gru_ppo (latest)` `+1024.94` (`0.52 m`, `85.7%` FOV, `12.9%` Coll), `lewm_rl_modelfree (best)` `+1012.76` (`0.49 m`, `84.3%` FOV, `12.9%` Coll), `gru_ppo (best)` `+975.15` (`0.49 m`, `86.8%` FOV, `21.4%` Coll), `hjepa_gru_ppo (best)` `+969.75` (`0.54 m`, `80.6%` FOV, `15.7%` Coll).
  - **Target-Lost Recovery (`force_lost_spawn=True`, Stages 1, 5, 6):** `lewm_rl_modelfree (best)` achieved **`+892.61`** (`0.78 m` MAE, `80.6%` FOV, **`3.3%` Coll**; `latest`: `+888.48`, `3.3%` Coll), followed by `hjepa_gru_ppo` (`latest`: `+713.53`, `6.7%` Coll; `best`: `+684.71`, `16.7%` Coll), while `gru_ppo` lagged at `+406.06` (`best`, `40.0%` Coll) / `+490.72` (`latest`, `30.0%` Coll).
- **Sensor-Noise Held-Out Evaluation (`--sensor-noise`, `best_model.pt`, `seed=5000`, `episodes=10`, `benchmark_mac_1m_ppo_noisy.json`):**
  - **Mixed 7-Stage:** `gru_ppo` `+1009.57` (`0.48 m`, `88.8%` FOV, `17.1%` Coll), `lewm_rl_modelfree` `+995.26` (`0.46 m`, `87.2%` FOV, `18.6%` Coll), `hjepa_gru_ppo` `+944.56` (`0.56 m`, `82.9%` FOV, `20.0%` Coll).
  - **Front-Spawn 7-Stage:** `gru_ppo` `+1081.48` (`0.37 m`, `90.5%` FOV, `12.9%` Coll), `hjepa_gru_ppo` `+1011.86` (`0.43 m`, `85.3%` FOV, `17.1%` Coll), `lewm_rl_modelfree` `+1002.71` (`0.42 m`, `86.3%` FOV, `18.6%` Coll).
  - **Target-Lost Recovery (`--sensor-noise`):** `lewm_rl_modelfree` maintained **`+828.01`** (`0.70 m` MAE, `76.3%` FOV, **`10.0%` Coll**) vs `hjepa_gru_ppo` `+514.24` (`23.3%` Coll) and `gru_ppo` `+418.31` (`40.0%` Coll).
- **World-Model Health (TensorBoard):** `lewm_rl_modelfree` `losses/jepa_aux` decayed `0.4368 -> 0.2523`; `hjepa_gru_ppo` remained non-collapsed throughout (`jepa_pred_lo`: `0.2516 -> 0.1400`, `jepa_pred_hi`: `0.2968 -> 0.2042`, `sigreg_lo`: `0.5772 -> 0.2071`, `sigreg_hi`: `0.5611 -> 0.1961`, `z_lo_std=0.7978`, `z_hi_std=0.7915`).

### Clean `1.00 m` Multi-Quality Dataset (`outputs/datasets/ackbot_7stage_1m_mixed_280k`)
- Collected in `46s` (`~7.8k SPS`, `8` async envs) from `exp_20261214_184305_mac_1m_gru_ppo_s42`: `280,000` `float16` transitions (`40,000`/stage across S1..S7, `754` episodes, `124.81 MB`, `finite_check=true`).
- Quality breakdown (`dataset_report.json`): `expert` (`112k`, mean rew `1.568`, FOV `87.4%`, `14.2%` CollEp), `noisy_expert` (`84k`, `1.131`, FOV `71.0%`, `28.2%` CollEp), `mid_checkpoints` (`56k` from `graduated_stage_{1,3,5}.pt`, `0.767`, FOV `66.0%`), `exploratory` (`28k`, `0.068`, FOV `55.5%`).

### Track B: `hjepa_tdmpc2` Offline (`460.8k` steps) & O2O (`122.9k` steps)
- **Offline (`exp_20261214_202901_mac_1m_hjepa_tdmpc2_offline`, `--bc-coef 0.50 --cql-coef 0.05 --wm-pretrain-steps 250 --device mps`, `best_model.pt` @ `230.4k`):**
  - Hierarchical MPPI cut Mixed collisions in half vs policy prior (`17.1%` vs `34.3%`) and improved Dist MAE (`1.38 m` vs `1.57 m`), with Mixed return `+395.05` (MPPI) vs `+411.20` (`--no-planner`). Under `--sensor-noise`, `--no-planner` scored `+437.16` (`1.21 m` MAE, `60.7%` FOV, `40.0%` Coll).
- **Offline-to-Online (`exp_20261214_210110_mac_1m_hjepa_tdmpc2_o2o`, `--bc-coef 0.25 --cql-coef 0.0 --offline-ratio 0.50 --device mps`, `best_model.pt` @ `122.9k`):**
  - Raising online BC anchoring to `0.25` prevented the prior collapse seen in pre-fix `v2` (`bc_coef=0.05`): `--no-planner` improved to **`+508.30`** clean (`1.56 m` MAE, `53.7%` FOV, **`8.6%` Coll**) and **`+566.65`** noisy (`1.21 m` MAE, `61.7%` FOV, `17.1%` Coll).
  - Hierarchical MPPI reached `+408.23` Mixed (`11.4%` Coll) and `+469.60` Front-Spawn (`8.6%` Coll), while Target-Lost MPPI scored `+33.07` (`16.7%` Coll) due to `H=20` latent rollout inaccuracy off-distribution.
  - World-model / Q health (TB at `122.9k`): `z_lo_std=1.0098`, `z_hi_std=0.9700`, `sigreg_lo=0.0357`, `sigreg_hi=0.0266`, `jepa_pred_lo=0.1638`, `jepa_pred_hi=0.2669`, `q_scale_lo=11.52`, `q_scale_hi=34.96`.
- **Recorded Showcase Videos (`outputs/videos/`):** `lewm_ppo_stages1357_s5000.mp4` (`S1 +850.5`, `S3 +618.0`, `S5 +1352.1`, `S7 +1638.3`, 0 collisions), `lewm_ppo_custom_scenarios.mp4`, `hjepa_tdmpc2_o2o_stages137_s5000.mp4` (`S1 +855.4`, `S3 +273.7`, `S7 +248.2`, 0 collisions).

---

## 2026-12-14 — World-Model, Planner, RL & Evaluation Methodology Audit Fixes

### Bugs Found & Fixed
1. **Zero-Gradient `belief_gru` & Latent Space Mismatch (`lewm_jepa.py`, `hjepa.py`, `lewm.py`, `lewm_tdmpc2.py`, `hjepa_tdmpc2.py`):**
   - *Root cause:* `encode_sequence()` unrolled `belief_gru` from `h_0 = 0, prev_a = 0`, but all losses only branched from `t = 0`, leaving `weight_hh_l0` and `prev_action` weights at **exact `0.0` gradient** while `step_belief()` injected untrained recurrent drift at eval.
   - *Fix:* Added residual `belief_fuse` skip (`z_obs + belief_fuse(...)`), zeroed `prev_a` across `episode_dones[t - 1]`, added warmed-up recurrent rollout anchors (`t_ctx = max(1, horizon // 2)` in `LeWMJEPA`, `t_ctx = k` micro + macro in `HJEPAWorldModel`), and supervised filtered belief states on reward/Q.
2. **`128×` Under-Weighted JEPA Cosine Prediction Loss (`lewm_jepa.py`, `hjepa.py`):**
   - *Root cause:* `(F.normalize(pred) - F.normalize(tgt)).pow(2).mean(dim=-1)` divided by `D = 128`, shrinking dynamics prediction error to `~0.015` so SIGReg dominated `~72%` of `jepa_aux`.
   - *Fix:* Changed normalized cosine error to `.sum(dim=-1)` (`2 - 2 * cos_sim`, `O(1)`).
3. **Q-Network Corruption & SAC Hidden-State Misalignment (`lewm_tdmpc2.py`, `lewm_rl_modelfree.py`):**
   - Froze `q_net` parameters during `pi_loss.backward()` in `lewm_tdmpc2` and `lewm_rl_modelfree` (SAC), and aligned SAC `next_feats` with per-step post-`obs` GRU hidden states.
4. **MPPI `num_pi_trajs` Identical Clones & Missing `reset_mask` (`mppi.py`, `lewm.py`, `lewm_tdmpc2.py`):**
   - Sampled `1` deterministic mean + `n_pi - 1` stochastic policy-prior rollouts (`_sample_pi_step`) and added `MPPIPlanner.reset_mask()`.
5. **`hjepa_tdmpc2` Macro-Chunk, `MacroActionEncoder` & Warm-Start Fixes (`hjepa.py`, `hjepa_tdmpc2.py`):**
   - Removed `std_a` from `MacroActionEncoder` (eliminating `std_a == 0` OOD shortcut), masked mid-chunk truncations (`macro_td_mask`) across all macro RL/BC/CQL heads, snapshotted `q_scale_lo`/`q_scale_hi` scalars before division to prevent in-place autograd crashes, and added per-session `_session_grad_steps` so `--wm-pretrain-steps` runs on `--warm-start`.
6. **On-Policy Collision Transition Coverage (`rollout.py`, `runner.py`, `lewm_rl_modelfree.py`, `hjepa_gru_ppo.py`):**
   - Stored `next_obs` in `RolloutBuffer` so on-policy JEPA trains on terminal collision transitions without crossing reset boundaries.
7. **Evaluation & Environment Methodology (`mujoco_follow_env.py`, `runner.py`, `evaluator.py`, `eval_policy.py`, `compare_runs.py`):**
   - Switched default test seed from `1000` (validation seed) to disjoint `5000`, added `--checkpoints` and `--sensor-noise` to `compare_runs.py`/`eval_policy.py`, decoupled `force_front_spawn` from target pauses/reversals/escapes (`disable_target_perturbations`), gated close-range `in_fov` on front-camera clearance (`_last_min_front_cam >= dist - 0.15`), and persisted CLI overrides into `run_dir/config.yaml`.

### Verification
- `ruff check ackermann_follow scripts tests`: `All checks passed!`
- `pytest` headless + 3D demo suites: `44 passed` (`39` core + `5` demo_3d).

### Historical Pre-Fix Benchmarks (`2026-12-09`, Superseded by Post-Fix Runs Above)

> [!NOTE]
> The table below reflects pre-fix (`2026-12-09`) runs retained solely for historical comparison prior to the `eb1cae9` fixes and `outputs/` wipe.

| Model / Variant | Checkpoint | Inference Mode | Composite (S1–S7) | FOV Lock | Collision Rate | S1 | S2 | S3 | S4 | S5 | S6 | S7 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`gru_ppo` (`v5`, `1.00 m`)** | `exp_20261209_152954_vm_7stage_1m_ppo_v5/checkpoints/best_model.pt` | Model-free (`~1.5M` steps total) | **`+984.92`** | **`87.7%`** | `23.8%` (5/21) | `+842.6` | `+838.4` | `+795.0` | `+935.0` | `+1370.9` | `+742.7` | `+1369.8` |
| **`hjepa_tdmpc2` Offline (`v2`)** | `exp_20261209_162039_vm_hjepa_1m_offline_v2/checkpoints/best_model.pt` | **Hierarchical MPPI** (`0` online steps) | **`+764.49`** | **`68.0%`** | **`9.5%`** (2/21) | `+660.3` | `+779.0` | `+791.3` | `+599.6` | `+1145.0` | `+414.3` | `+962.1` |
| **`hjepa_tdmpc2` Offline (`v2`)** | `exp_20261209_162039_vm_hjepa_1m_offline_v2/checkpoints/best_model.pt` | Policy Prior only (`--no-planner`, 200+ Hz) | **`+715.95`** | `65.5%` | `14.3%` (3/21) | `+720.0` | `+726.0` | **`+868.0`** | `+329.4` | `+1061.5` | `+317.3` | `+989.5` |
| **`hjepa_tdmpc2` O2O (`v2`)** | `exp_20261209_181641_vm_hjepa_1m_o2o_v2/checkpoints/best_model.pt` | **Hierarchical MPPI** (`123k` online steps) | `+650.96` | `64.9%` | **`4.8%`** (1/21) | `+555.2` | `+662.6` | `+768.6` | `+370.6` | `+966.5` | `+577.9` | `+655.3` |
| **`hjepa_tdmpc2` O2O (`v2`)** | `exp_20261209_181641_vm_hjepa_1m_o2o_v2/checkpoints/best_model.pt` | Policy Prior only (`--no-planner`, `bc=0.05`) | `+142.23` | `42.6%` | `33.3%` (7/21) | `+274.1` | `+306.4` | `+70.9` | `+38.3` | `+164.5` | `-72.4` | `+213.8` |

---

## 2026-12-09 to 2026-12-10 — `1.00 m` Goal Migration, Offline Conservatism, Dual-Budget MPPI & Full Offline-to-Online Pipeline (`4885e6f`)

### Design Choices & Implementations
- **Target Follow Distance (`0.80 m → 1.00 m`):** Updated `RobotConfig.target_follow_distance` in `ackermann_follow/config.py`, wired `following.target_distance: 1.00` in `configs/robot_params.yaml`, and replaced hardcoded `"goal 0.80 m"` labels in `scripts/demo_3d.py`, `scripts/record_video.py`, and `docs/mujoco_env_roadmap.md` with dynamic `cfg.target_follow_distance`.
- **Stabilized Offline RL Conservatism in `HJEPATDMPC2Agent` (`ackermann_follow/algos/hjepa_tdmpc2.py`):**
  1. **Running Q-Scale Normalization (`q_scale_lo`, `q_scale_hi`):** Persistent EMA buffers scaling `Q_pi / q_scale` so `entropy_coef` (`0.01`) and `bc_coef` remain invariant as `Q` grows from `0` to `150+` (backfilled on `load_state_dict` for backward compatibility).
  2. **Advantage-Weighted TD3+BC (`bc_coef`, `awr_beta`):** Anchors `policy_prior_lo` to micro dataset actions `a_t` and `policy_prior_hi` to macro chunk means, weighted by `clamp(exp(awr_beta * adv / q_scale), 0.05, 2.5) * (1 - terminated)` so good trajectories anchor the prior while crash transitions are down-weighted.
  3. **CQL-Lite OOD Q Penalty (`cql_coef`):** Penalizes `relu(Q(z, a_rand) - Q(z, a_data).detach()) / q_scale` on uniform random actions to curb OOD Q-extrapolation without biasing in-distribution values.
- **Dual-Budget Hierarchical MPPI & Ablation Controls (`ackermann_follow/planners/mppi.py`, `scripts/train.py`, `scripts/eval_policy.py`):**
  - Added per-call `num_samples_override` / `num_elites_override` / `num_iterations_override` on `HierarchicalMPPIPlanner.plan(...)`: lightweight `64 × 2` MPPI during stochastic online rollouts (~3× faster on CPU), full `128 × 3` MPPI during deterministic evaluation.
  - Added `use_planner` switch + `--no-planner` and `--all-stages` in `eval_policy.py` for clean Policy Prior vs. Hierarchical MPPI ablations across all 7 stages.
  - Added `--bc-coef`, `--cql-coef`, `--wm-pretrain-steps`, and `--eval-freq` CLI overrides in `scripts/train.py`.

### Bugs Found & Fixes
- **Critical Bug — Legacy `gru_ppo` `--warm-start` Silent Key Mismatch (`ackermann_follow/engine/runner.py`):**
  - *Symptom:* `runner.py` called `agent.load_state_dict(sd, strict=False)` directly on `--warm-start` without remapping legacy `ActorCritic` keys (`cam_conv.*`, `actor_mean.*`, `critic.*`) to modular `GRUPPOAgent` keys (`encoder.*`, `actor.*`, `critic.net.*`), which would have silently initialized Stage-7 fine-tuning from random weights.
  - *Fix:* Applied `remap_legacy_actor_critic_state_dict(sd)` when `algo_name == "gru_ppo"` and logged loaded/missing/unexpected key counts (`54 keys | missing=0, unexpected=0`).
- **Diagnostic Finding — O2O Policy Prior Drift when `bc_coef` Dropped Too Steeply (`0.50 → 0.05`):**
  - *Observation:* In `vm_hjepa_1m_o2o_v2`, relaxing `bc_coef` to `0.05` caused raw `--no-planner` Policy Prior performance to fall from `+715.95 → +142.23`, even though Hierarchical MPPI reached `4.8%` collision rate (`+650.96`).
  - *Takeaway:* Future O2O runs should keep a gentler `bc_coef ≈ 0.20–0.30` (or anneal gradually from `0.50`) to retain the strong `+716` Policy Prior alongside O2O's `4.8%` collision safety.

### Experiments & Results
1. **`exp_20261209_152954_vm_7stage_1m_ppo_v5` (`gru_ppo` `1.00 m` fine-tune):**
   - Warm-started from `vm_7stage_sensory_v4/checkpoints/best_model.pt` (`54/54` keys), trained `307,200` steps across 6 async CPU workers (`~176 SPS`, `29.8 min`).
   - Deterministic 7-stage × 3-ep eval (`best_model.pt`): **`+984.92` composite | `87.7%` FOV | `23.8%` coll**, holding `1.01 m` on Stage 5 (`+1370.9`, `0%` coll) and `1.00 m` on Stage 7 (`+1369.8`).
2. **Dataset `outputs/datasets/ackbot_7stage_1m_mixed_280k`:**
   - Updated `configs/data_collection.yaml` to use `vm_7stage_1m_ppo_v5/checkpoints/best_model.pt` for `expert` (40%) and `noisy_expert` (30%).
   - Collected `280,056` transitions (`40,008` exact per stage × 7 stages), `642` episodes (`436.2` mean len), **`126.16 MB`** (`float16`, 5 shards), `finite_check: true`, `CollEp = 20.9%` (`134` crashes), `FOV = 70.0%`, `Rev = 26.2%`, `Rew(p5/p50/p95) = -0.24 / +1.44 / +2.05`.
3. **`exp_20261209_162039_vm_hjepa_1m_offline_v2` (Stabilized Offline `hjepa_tdmpc2`):**
   - Warm-started `wm.*` from Run #1 (`JEPA lo/hi = 0.038/0.059`), trained `460,800` virtual steps (`4,800` grad steps, `wm_pretrain_steps=250`, `bc_coef=0.50`, `cql_coef=0.05`, `115 min`).
   - Zero divergence: `Loss(P)` stayed in `[-1.16, -0.39]`, entropy stayed healthy (`~+0.55`), `JEPA(lo/hi)` reached **`0.032 / 0.050`**.
   - Periodic 1-ep eval peaked at **`+781.98`** (Step `230,400`, `best_model.pt`) and hit **`0.0%` collisions** at Step `345,600`.
   - Full 7-stage × 3-ep benchmark (`best_model.pt`):
     - Hierarchical MPPI: **`+764.49` | `68.0%` FOV | `9.5%` coll** (**0% crashes on 6 of 7 stages**: S1, S2, S3, S5, S6, S7).
     - Policy Prior (`--no-planner`): **`+715.95` | `65.5%` FOV | `14.3%` coll** (runs at 200+ Hz, `0.97 m` S1 / `0.96 m` S2 / `+868` S3).
4. **`exp_20261209_181641_vm_hjepa_1m_o2o_v2` (Offline-to-Online `hjepa_tdmpc2`):**
   - Warm-started from offline `v2` `best_model.pt` (`263/263` keys), `50/50` mixed replay (`--preload-dataset`), `122,880` online env steps (`80` iters, `bc_coef=0.05`, `cql_coef=0.0`, `~13–15 SPS` on 6 CPU workers, `161 min`).
   - Periodic eval climbed monotonically (`+473.7 → +559.7 → +654.7`) with **`0.0%` collisions** on the final two evals.
   - Full 7-stage × 3-ep benchmark (`best_model.pt`):
     - Hierarchical MPPI: **`+650.96` | `64.9%` FOV | `4.8%` coll (1 crash in 21 episodes — 5× safer than `gru_ppo`; 0% crashes on S1, S2, S4, S5, S6, S7)**.

---

## 2026-12-09 (Early) — First `280k` (`0.80 m`) Dataset & Unconstrained Offline `hjepa_tdmpc2` Baseline

### Experiments & Results
1. **Dataset `outputs/datasets/ackbot_7stage_mixed_280k` (`0.80 m`):**
   - Collected `280,056` transitions (`40,008`/stage, `617` eps, `126.49 MB` across 5 shards, **99.77%** `next_obs` deduplication, `~398 SPS`, `CollEp = 17.8%`, `FOV = 68.6%`, `Rev = 27.3%`).
2. **`exp_20261209_024734_vm_hjepa_offline_280k` (Unconstrained Offline `hjepa_tdmpc2`, `307,200` virtual steps / `3,200` grad steps, `60.4 min`):**
   - Step `76,800` (WM-only warmup, `800` grad steps): `+241.71` composite (`S1: +557`, `S3: +656`).
   - Step `153,600` (`1,600` grad steps, `best_model.pt`): peaked at **`+320.93`** (`S1: +546`, `S2: +674`, `S3: +721`, `S4: +407`, `S5: +263`).
   - Step `307,200` (`3,200` grad steps): `JEPA(lo/hi)` converged to **`0.038 / 0.059`** and collisions dropped to `14.3%`, **but** composite dropped to `+186.96` (`FOV 34.0%`).

### Root Cause Diagnosed
- **Offline RL OOD Q-Extrapolation & Entropy Collapse:** Without offline policy anchoring or Q-scale normalization, `Loss(P)` drifted from `-17.0 → -32.3` and squashed entropy collapsed to `-4.47`, causing MPPI to chase hallucinated high-Q timid states instead of tracking the target. Directly motivated the `4885e6f` conservatism upgrades above.

---

## 2026-12-02 — Multi-Quality Sharded Data Pipeline & 2-Level H-JEPA + TD-MPC2 Architecture (`f55901f`)

### Design Choices & Implementations
- **Memory-Efficient Sharded Replay (`ackermann_follow/buffers/sequence_replay.py`):**
  - Added `float16` observation storage (precision `~1.5–2.5 mm`, 10× finer than physical sensor noise) with transparent `float32` upcasting on batch sampling.
  - Added `save_sharded()` with lossless `next_obs` deduplication (storing `next_obs` only on episode resets, shard ends, or synthetic diffs — cutting `280k` dataset disk size from `~1.1 GB` raw to `~126 MB`).
  - Added cached `stage_balanced=True` sampling and `MixedReplaySampler` for `50/50` offline-to-online batch mixing.
- **4-Tier Mixed-Quality Data Collector (`scripts/collect_data.py`, `configs/data_collection.yaml`):**
  - Mixes `40%` Stage-7 expert PPO, `30%` temporally correlated Ornstein–Uhlenbeck + steering-burst perturbed expert PPO (overcomes `1.047 rad/s` Ackermann steering rate limit to generate off-manifold recoveries & wall collisions), `20%` verified 490-D mid-training Stage 1/3/5 PPO pool, and `10%` smooth exploratory Ackermann primitives.
  - Enforces exact per-stage quotas across Stages `1..7`, toggles domain randomization via new `MuJoCoAckermannFollowEnv.set_sensor_noise()`, forces episode boundaries at every `(source, stage)` switch so sequences never stitch across stages, and writes `dataset_report.json`.
- **2-Level Hierarchical JEPA World Model (`ackermann_follow/models/world_models/hjepa.py`):**
  - Micro level (`dt = 0.05 s`): `SpatialSensorEncoder` + GRU belief + top-down `z_hi`-conditioned residual predictor `P_lo(z_lo, a, z_hi)`.
  - Macro level (`dT = K · 0.05 s`, `K = 5` → `0.25 s`/hop): `online_proj_hi` + `MacroActionEncoder(a_{0..K-1})` (with aligned `encode_constant(a_bar)`) + macro residual predictor `P_hi(z_hi, u_m)`.
  - Dual EMA target encoders (`τ = 0.99`) and real-valued Epps–Pulley SIGReg anti-collapse loss at **both** levels (CPU/MPS/CUDA safe).
- **Coupled `HierarchicalMPPIPlanner` & `HJEPATDMPC2Agent` (`mppi.py`, `hjepa_tdmpc2.py`, `runner.py`):**
  - Plans `5` micro hops + `3` macro tail hops = `20` steps (`1.0 s`) of effective lookahead in only `8` forward hops (`1.55M` trainable params total, `0.57M` WM params).
  - Separated Q-frozen backward pass for policy priors so actor updates never corrupt Q networks or `MacroActionEncoder`.
  - Extended `engine/runner.py` and `scripts/train.py` with `--preload-dataset`, `--offline-ratio`, `--offline-grad-steps`, and `--eval-episodes`.

### Bugs Found & Fixes
- **Legacy `426-D` Checkpoint Exclusion:** Pre-collection audit caught that `exp_20261123_171156_vm_curriculum_v1` uses the legacy 2-channel camera encoder (`426-D`, pre-RGB mask); added upfront 490-D validation in `collect_data.py` and restricted the mid-training pool to verified `cam_ch=3` checkpoints (`v1`, `v2`, `v3`).
- **CPU MPPI Evaluation Bottleneck:** First smoke offline run (`256` samples × `4` iters × `3` eps × `7` stages) stalled >3 min on CPU eval; tuned defaults to `128 × 3` (`~2.7×` faster) and added `--eval-episodes`.
- **Smoke Sub-Block Episode Chopping:** Splitting `sensor_noise_prob = 0.5` on tiny smoke blocks chopped `exploratory` episodes to `17` steps (`0.85 s`); updated `collect_data.py` to alternate clean/noisy across blocks when `block_vec_steps < 300`.

### Verification
- `ruff check` passed (0 errors); `41/42` pytest passed (only pre-existing headless X11 OpenGL test in `test_demo_3d.py` skipped on headless VM); `14k` smoke dataset collected at `585 SPS` (`5.94 MB`) and offline smoke run dropped `JEPA(lo/hi)` `0.139/0.106 → 0.050/0.057` in 64 grad steps.

---

## 2026-11-25 — Package Rename, Interactive 3D Demo/WASD Game & Modular Multi-Algo Refactor (`a5646b9`, `d3ef304`)

### Design Choices & Implementations
- **Modular Multi-Algorithm Architecture (`a5646b9`):** Refactored monolithic PPO into shared `SpatialSensorEncoder` (`models/encoders.py`), reusable heads (`models/heads.py`), `BaseAgent` contract + `ALGO_REGISTRY` (`algos/registry.py`), `LeWMJEPA` + `MPPIPlanner`, and 4 initial algorithms (`gru_ppo`, `lewm`, `lewm_rl_modelfree`, `lewm_tdmpc2`) with backward-compatible `ActorCritic` / `train_ppo.py` shims.
- **Interactive 3D OpenGL Showcase & Playable Human Game (`scripts/demo_3d.py`):** Added live MuJoCo OpenGL rendering (`mjr_render`, no `mjpython` needed), Auto Tour + WASD Human-Target control with wall sliding, 3D sensor overlays (LiDAR, camera FOV fan, goal ring, trails), PiP front-cam, and MP4 recording.
- **Canonical Package Rename (`d3ef304`):** Renamed package and Gym env ID from `ackerman_follow` / `AckermanFollow-v0` to `ackermann_follow` / `AckermannFollow-v0` (later removed leftover `ackerman_follow/` `__pycache__` directory during 2026-12-02 housekeeping).

---

## 2026-11-24 (Late) — 7-Stage Curriculum, Sensory Noise & `0.80 m` PPO Mastery (`841dd47` .. `fc3d239`)

### Design Choices & Fixes
- **7-Stage Curriculum (`841dd47`):** Split dead-end turnarounds into Stage 5 (wall-hug) and Stage 6 (middle walk), promoted combined L-turn → dead-end to Stage 7 (`950` steps), added target pauses/reversals, `25%` behind-car lost starts, and training domain randomization (`sensor_noise=True`: Gaussian ray noise, ray dropouts, `±1°` LiDAR yaw roll, `1–3`-step RGB mask blink-outs + column jitter, state noise, `±15%` floor friction jitter).
- **Front-Corner Clearance & Threshold Calibration (`bf525eb`, `fc0b23d`, `62044a4`):** Added steep quadratic + linear clearance penalties (`0.62 m` LiDAR / `0.50 m` front non-human camera) to protect front wheels (~`0.39 m` from rear LiDAR), widened Stage 3 corner arc, and tuned graduation thresholds (`S1:540, S2:430, S3:680, S4:620, S5:600, S6:580`).

### Experiments & Results (`0.80 m` Goal, `gru_ppo`, `sensor_noise=True`)
| Experiment | Steps | Stages Reached | Best Composite | FOV | Collision | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `exp_20261124_183719_vm_7stage_sensory_v1` | `319k` | S1 | `+753.71` (S1) | `39.4%` (S1–S4) | `0.0%` | Early Stage 1 policy (saved for dataset mid-pool) |
| `exp_20261124_190839_vm_7stage_sensory_v2` | `1.03M` | S1–S3 | `+751.99` (`+827.62` S1–S3) | `90.7%` | `25.0%` | Graduated S1–S2, mastered S3 (saved for dataset mid-pool) |
| `exp_20261124_205245_vm_7stage_sensory_v3` | `1.20M` | S1–S5 | `+822.14` | `73.6%` | `6.7%` | Graduated S3–S4, reached S5 (saved for dataset mid-pool) |
| **`exp_20261124_232557_vm_7stage_sensory_v4`** | `1.20M` | **S1–S7** | **`+1090.40`** | **`86.7%`** | **`9.5%`** | **Full 7-stage `0.80 m` PPO milestone** (`S1:914, S2:809, S3:1126, S4:943, S5:1351, S6:872, S7:1617`) |

---

## 2026-11-24 (Early–Mid) — Dead-End Turnarounds, Anti-Freeze Reward & Corridor Fixes (`0be2c4a` .. `1f126ee`)

### Design Choices & Fixes
- **Stage 3/4 Geometry & Reverse Penalty (`0be2c4a`):** Replaced impossible Stage 3 hairpin U-turn with exit loop, smoothed Stage 4 path, and gated reverse penalty by target bearing (allowing K-turns when target is behind while discouraging backing away when target is ahead).
- **Stage 5/6 Dead-End & Anti-Freeze (`83bdc9b`, `1f126ee`):** Added `2.40 m` dead-end turnaround corridor (`stage5_obstacles`) and `-0.18` anti-freeze penalty when idling out of FOV.

### Experiments & Results (`0.80 m` Goal, Clean Sensors)
- **`exp_20261124_010731_vm_rgbd_mask_s3_s4` (`599k` steps, S1–S4):** **`+1225.03` composite | `97.1%` FOV | `0.0%` collisions** (`S1:835, S2:1689, S3:1178, S4:1198`).
- **`exp_20261124_143534_vm_rgbd_mask_stage5_finetune` (`399k` steps, S1–S5):** `+1070.61` composite | `82.7%` FOV | `6.7%` collisions.
- **`exp_20261124_162940_vm_rgbd_mask_robust_v3` (`599k` steps, S1–S6):** `+1187.03` peak composite (`+981.81` final) | `84.2%–93.1%` FOV | `5.6%–11.1%` collisions.

---

## 2026-11-23 — Initial MuJoCo Workspace, Recurrent PPO Hardening & `490-D` RGB-D Mask Upgrade (`2161f59` .. `cc9413c`)

### Design Choices & Fixes
- **MuJoCo `AckermannFollow-v0` & 4-Wheel Ackermann MJCF (`2161f59`, `1e40b68`):** Built `ackbot.xml` matching `spec.txt` (`L=0.30 m, W=0.30 m, R_min=0.485 m`, `±0.75 rad` front hinges for `41.84°` inner wheel clearance), `BipedalHumanTarget` alternating 2-leg gait, `mujoco.mj_multiRay` sensors (geom group `0` only), spawn-safe `AsyncVectorEnv`, exact pre-tanh `TanhNormal` log-probs + MC squashed entropy, and truncated-episode GAE masking.
- **`426-D → 490-D` RGB-D Target Mask Upgrade (`cc9413c`):** Added `64`-ray front RGB target-detection mask aligned 1-to-1 with camera depth rays + target-locked soft-argmin polar attention so thin human legs are cleanly separated from corridor walls; added headless PIL/FFmpeg MP4 recorder (`scripts/record_video.py`).

### Experiments & Results
- **`exp_20261123_171156_vm_curriculum_v1` (`426-D`, no RGB mask, `599k` steps):** Plateaued at **`+298.78` composite** (`+555.80` S1–S2, `57.2%` FOV, `25.0%` coll) because depth-only rays couldn't reliably distinguish human legs from corridor walls.
- **`exp_20261123_185742_vm_rgbd_mask_v2` (`490-D` with RGB mask, `897k` steps):** Immediately jumped to **`+727.96` composite** (`+936.15` unlocked S1–S3, `81.8%` FOV), validating the `490-D` observation contract used by all subsequent RL and World-Model algorithms.
