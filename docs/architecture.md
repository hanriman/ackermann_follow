# AckBot Architecture & Sensor Contract

This document specifies the canonical `490-D` sensor observation contract, shared `SpatialSensorEncoder`, all six registered RL & World-Model algorithms (`gru_ppo`, `hjepa_gru_ppo`, `lewm`, `lewm_rl_modelfree`, `lewm_tdmpc2`, `hjepa_tdmpc2`), truncated-episode GAE, and 4-wheel Ackermann kinematics derived from `spec.txt` and `configs/robot_params.yaml`.

---

## 1. Canonical Observation, Action & Goal Contract (`490-D` / `2-D`)

Defined in `ackermann_follow/config.py` (`RobotConfig`) and `configs/robot_params.yaml`:

| Slice | Name | Dim | Physical Range | Normalized Range | Ordering / Convention |
| :--- | :--- | :---: | :--- | :--- | :--- |
| `[0 : 64]` | Front camera depth | `64` | `[0.15, 5.00] m` | `[0.0, 1.0]` | Right-to-left (`-42.5°` to `+42.5°` in REP 103 yaw), matching `cam_angles` in `[-1.0, +1.0]` |
| `[64 : 128]` | Front camera RGB target mask | `64` | `{0, 1}` target bbox | `{0.0, 1.0}` | Aligned 1-to-1 with camera depth rays (`1.0` = detected target span, `0.0` = obstacle/empty) |
| `[128 : 488]` | Planar 2D LiDAR | `360` | `[0.10, 3.00] m` | `[0.0, 1.0]` | Counter-clockwise starting from `+X` (`0` to `2π`, `1°` step) |
| `[488 : 490]` | Proprioception (`v`, `steer`) | `2` | `v ∈ [-0.40, 0.80] m/s`, `δ ∈ [-0.553953, +0.553953] rad` | `[-1.0, 1.0]` | Normalized via `RobotConfig.normalize_state()` / `normalize_action()` |

* **Normalization:** `norm_range = (clip(d, d_min, d_max) - d_min) / (d_max - d_min)` (`0.0` = closest hit, `1.0` = max/empty range).
* **Following Goal:** `target_follow_distance = 1.00 m` (configured via `following.target_distance` in `configs/robot_params.yaml`).
* **Control Rate:** `dt = 0.05 s` (`20 Hz`).
* **Action Space (`2-D`):** Physical `[v, steer]` (`[-0.40, 0.80] m/s`, `[-0.553953, +0.553953] rad`, rate-limited at `1.0472 rad/s`) scaled from `tanh(u) ∈ (-1, 1)`.

---

## 2. Shared Spatial Backbone (`ackermann_follow/models/encoders.py`)

Every algorithm (`gru_ppo`, `hjepa_gru_ppo`, `lewm`, `lewm_rl_modelfree`, `lewm_tdmpc2`, `hjepa_tdmpc2`) shares `SpatialSensorEncoder`:

1. **Proximity Inversion (`1.0 - range_norm`):** Converts empty max-range rays to `0.0` and close hits to `~1.0` so thin targets produce strong activations against empty space.
2. **Thin-Target-Preserving Pooling & Target-Locked Polar Features:** A human leg (`r = 0.09 m`) at `2.0 m` subtends only `~5°` (~4 camera rays / ~5 LiDAR rays). Both 1D CNN branches concatenate `AdaptiveMaxPool1d` + `AdaptiveAvgPool1d`:
   * **Camera:** `3`-channel CoordConv `[cam_prox, cam_mask, cam_coord]` (`64 → 32 → 16` → `MaxPool(4) + AvgPool(4)` → `256-D`) + `6` target-locked polar features (`target_soft_bearing`, `target_prox`, `target_vis`, symmetric right/center/left obstacle maxima).
   * **LiDAR:** Circular-padded `_CircularConv1d` (`F.pad(..., mode="circular")`, MPS/CPU/CUDA safe; `360 → 120 → 40` → `MaxPool(8) + AvgPool(8)` → `512-D`) + `11` polar features (`soft_cos`, `soft_sin`, `max_prox`, 8-sector maxima).
   * **State:** `2 → 16` MLP → fused `144 → 128-D` spatial embedding.
3. **Device-Safe Scaling & Exact `TanhNormal` (`models/heads.py`):**
   * `ActionScalerMixin` registers all physical action scaling constants via `register_buffer(...)`.
   * `TanhGaussianActor` stores pre-tanh `raw_u` for drift-free PPO log-probs (`2 * (log(2) - u - softplus(-2u))`) and uses 1-sample reparameterized MC squashed entropy.
   * `RewardHead` and `TwinQNet` support Two-Hot symlog distributional prediction (`101` bins over `[-10, 10]` in symlog space).

---

## 3. Registered Algorithms (`ackermann_follow/algos/registry.py`)

All agents inherit from `BaseAgent` (`init_state`, `reset_state_mask`, `act`, `export_metadata`), so `engine/evaluator.py`, `scripts/eval_policy.py`, `scripts/demo_3d.py`, and `scripts/record_video.py` work identically across every algorithm.

### A. Recurrent Spatial PPO (`gru_ppo`, `algos/gru_ppo.py`)

```mermaid
flowchart LR
    OBS["490-D Obs<br/>(64 depth + 64 mask + 360 lidar + 2 state)"] --> ENC["SpatialSensorEncoder<br/>(Cam CoordConv + LiDAR CircularConv + State MLP -> 128-D)"]
    ENC --> GRU["GRU(128, 128)<br/>(zeroed on episode_dones)"]
    ENC --> CAT["Residual Skip Concat (256-D)"]
    GRU --> CAT
    CAT --> ACT["TanhGaussianActor<br/>(exact u + MC squashed entropy)"]
    CAT --> CRI["ValueCritic -> V(s)"]
```

- **Truncated-Episode GAE (`buffers/rollout.py`):** Collisions (`terminated=True`) receive zero bootstrap; time-limit completions (`truncated=True, terminated=False`) fold `gamma * V(next_obs)` into `rewards[t]`, and GAE masks both bootstrapping and eligibility traces with `1 - episode_dones[t]` (`terminated | truncated`).
- Legacy `ActorCritic` checkpoints are remapped automatically via `remap_legacy_actor_critic_state_dict()`.

### B. 2-Level Hierarchical JEPA + Recurrent Spatial PPO (`hjepa_gru_ppo`, `algos/hjepa_gru_ppo.py`)

```mermaid
flowchart LR
    OBS["490-D Obs Sequence<br/>[seq_len=64, B]"] --> ENC["HJEPAWorldModel<br/>SpatialSensorEncoder (use_recurrent_belief=False)"]
    ENC --> ZLO["Micro Latent z_lo (128-D)<br/>5-step P_lo (0.05s) + SIGReg"]
    ZLO --> ZHI["Macro Latent z_hi (128-D)<br/>4-macro-step P_hi (K=5, 1.0s) + SIGReg"]
    ZLO & ZHI --> GRU["Policy GRU(256, 128)<br/>64-step (3.2s) BPTT, zeroed on episode_dones"]
    ZLO & ZHI & GRU --> REP["Residual Hierarchical Rep<br/>[z_lo, z_hi, gru_out] (384-D)"]
    REP --> ACT["TanhGaussianActor"]
    REP --> CRI["ValueCritic -> V(s)"]
```

- **Exact Hidden-State Alignment:** All temporal memory resides in `self.gru` (`use_recurrent_belief=False` inside `self.wm`) so rollout hidden states stored in `RolloutBuffer` match BPTT updates exactly.
- **Episode-Boundary-Safe Auxiliary H-JEPA Loss:** During each PPO minibatch update, samples a random `H = macro_horizon * macro_stride = 20`-step (`1.0 s`) window inside the `64`-step BPTT chunk, uses stored `RolloutBuffer.next_obs` so terminal collision transitions are trained while `valid_mask[t]` masks post-reset boundaries, adds `jepa_aux_coef * wm.compute_hjepa_loss(...)`, and updates EMA targets via `wm.update_ema()`. Supports `--warm-start-wm` from any `HJEPAWorldModel` checkpoint.

### C. Flat JEPA World Models (`lewm`, `lewm_rl_modelfree`, `lewm_tdmpc2`)
Built on `LeWMJEPA` (`models/world_models/lewm_jepa.py`): online `SpatialSensorEncoder` + EMA target encoder + optional residual GRU belief (trained via warmed-up rollout anchors) + single-step (`dt = 0.05 s`) latent residual predictor + `O(1)` cosine/MSE loss + real-valued Epps–Pulley SIGReg anti-collapse loss (no complex FFT kernels).
- `lewm`: Self-supervised JEPA + Two-Hot `RewardHead` + `TerminationHead` + `MPPIPlanner`.
- `lewm_rl_modelfree`: Model-free `ppo` or `sac` (with Q-frozen actor updates and aligned `next_feats` GRU states) over flat 1-level JEPA latents with episode-boundary-masked auxiliary JEPA loss or `--warm-start-wm`.
- `lewm_tdmpc2`: Flat 5-step (`0.25 s`) TD-MPC2 over `LeWMJEPA` (Q-frozen `pi_loss`) + `MPPIPlanner`.

### D. 2-Level Hierarchical JEPA + TD-MPC2 (`hjepa_tdmpc2`, `models/world_models/hjepa.py`, `algos/hjepa_tdmpc2.py`)

```mermaid
flowchart TB
    OBS["490-D Obs Sequence [H=20]"] --> ENC["SpatialSensorEncoder<br/>Online + EMA Target"]
    ENC --> LO["Level 1 Micro JEPA (dt=0.05s)<br/>GRU Belief + P_lo(z_lo, a, z_hi)<br/>+ SIGReg(z_lo)"]
    LO --> HI["Level 2 Macro JEPA (dT=0.25s, K=5)<br/>MacroActionEncoder(a_0..4)<br/>P_hi(z_hi, u_m) + SIGReg(z_hi)"]
    LO --> HLO["Micro TD-MPC2 Heads<br/>R_lo, Done_lo, TwinQ_lo (+EMA), Pi_lo"]
    HI --> HHI["Macro TD-MPC2 Heads<br/>R_hi(K-step), Done_hi, TwinQ_hi (+EMA), Pi_hi"]
    HLO & HHI --> HMPPI["Dual-Budget Hierarchical MPPI<br/>5 Micro Hops + 3 Macro Hops = 1.0s Lookahead (8 Hops)"]
```

Key design mechanisms (`1.55M` trainable params total, `0.57M` WM params):
1. **Two-Timescale Lookahead:** Plans `5` micro hops (`dt = 0.05 s`) + `3` macro hops (`dT = 0.25 s`, `K = 5`) = **`1.0 s` (`20`-step) lookahead in only `8` model hops**—matching Ackermann cornering and dead-end K-turn timescales without compounding 20-step single-step rollout drift.
2. **Offline Conservatism & Scale Stability:**
   - Running EMA `q_scale_lo` / `q_scale_hi` normalization keeps Q-maximization, entropy (`entropy_coef = 0.01`), and BC loss scale-invariant.
   - **Advantage-Weighted TD3+BC (`bc_coef`, `awr_beta`):** Anchors `policy_prior_lo` and `policy_prior_hi` toward high-advantage non-colliding dataset actions (`0.50` offline → relaxed online), preventing OOD extrapolation and entropy collapse.
   - **CQL-Lite (`cql_coef`):** Penalizes `relu(Q(z, a_rand) - Q(z, a_data).detach()) / q_scale` on random OOD actions (`0.05` offline → `0.0` online).
3. **Dual-Budget Diverse MPPI & Ablation Mode:** Uses `64 × 2` MPPI during stochastic online rollouts (`deterministic=False`, ~3× faster on CPU), `128 × 3` MPPI during deterministic eval/deployment (`deterministic=True`), seeds `num_pi_trajs` with `1` deterministic + `n_pi - 1` stochastic policy-prior rollouts, and supports `use_planner = False` (`--no-planner`) to benchmark raw Policy Prior inference (200+ Hz).

---

## 4. 4-Wheel Ackermann Kinematics (`spec.txt`)

Given wheelbase $L = 0.30\text{ m}$, track width $W = 0.30\text{ m}$, and minimum center turning radius $R_{\min} = 0.485\text{ m}$:

* **Center virtual steering limit:** $\delta_{\max} = \arctan(L / R_{\min}) = \arctan(0.30 / 0.485) \approx 0.553953\text{ rad}$ ($31.74^\circ$).
* **Inner vs. outer wheel steering angles** at $\delta_{\max}$:
  $$\delta_{\text{inner}} = \arctan\!\left(\frac{L}{R_{\min} - W/2}\right) = \arctan\!\left(\frac{0.30}{0.335}\right) \approx 0.7303\text{ rad } (41.84^\circ)$$
  $$\delta_{\text{outer}} = \arctan\!\left(\frac{L}{R_{\min} + W/2}\right) = \arctan\!\left(\frac{0.30}{0.635}\right) \approx 0.4414\text{ rad } (25.29^\circ)$$

> [!IMPORTANT]
> In `ackermann_follow/assets/ackbot.xml`, front-wheel steering hinge limits and chassis deck corner clearances accommodate **$\pm 43^\circ$** (`±0.75 rad`) for the inner wheel, not just `±31.74°`.
