# AckBot Experiment & Engineering Log

Reverse-chronological record (**latest at the top**) of all architectural designs, engineering choices, bugs encountered, fixes applied, datasets collected, and quantitative benchmark results for `ackermann_follow`.

---

## Current Best Benchmarks (`1.00 m` Follow Goal, 7 Stages × 3 Deterministic Episodes = 21 Episodes)

> [!NOTE]
> **Historical Pre-Fix Runs (Superseded):** The `2026-12-09` benchmarks below (and the `2026-12-12` `clean_1m_*_s42` 3-arm runs) were collected prior to fixing `belief_gru` zero-gradient drift, `1/128` JEPA cosine loss scaling, `num_pi_trajs` deterministic cloning, `force_front_spawn` perturbation coupling, and `seed=1000` validation overlap. Re-run controlled benchmarks on held-out `seed=5000` before citing final numbers.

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
