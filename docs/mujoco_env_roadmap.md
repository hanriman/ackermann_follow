# MuJoCo Environment (`AckermannFollow-v0`) Specification & Contract

This document captures the implemented interface contract and physical modeling details connecting `ackermann_follow/assets/ackbot.xml` and `ackermann_follow/envs/mujoco_follow_env.py` to the unified training engine (`ackermann_follow/engine/runner.py`) and multi-quality dataset collector (`scripts/collect_data.py`).

---

## 1. Gymnasium Interface (`AckermannFollow-v0`)

* **Environment ID:** `AckermannFollow-v0` registered in `ackermann_follow/envs/__init__.py`.
* **Constructor Keyword Arguments:**
  * `auto_curriculum: bool`
  * `stage: int` (`1..7`)
  * `min_episodes_per_stage: int`
  * `stage_thresholds: dict[int, float]`
  * `replay_previous_ratio: float`
  * `sensor_noise: bool` (enables LiDAR/camera/mask/state noise + floor friction jitter during training; `False` by default for deterministic evaluation)
  * `terminate_on_collision: bool` (default `True`; can be toggled `False` via `set_terminate_on_collision` for exploratory non-terminating wall-contact physics data)
* **Methods & Attributes:**
  * `env.unwrapped.stage -> int`: active curriculum stage for the current episode (`env.get_attr("stage")` in `SyncVectorEnv` / `AsyncVectorEnv`).
  * `env.unwrapped.set_unlocked_stage(unlocked_stage: int) -> None`: called via `env.call("set_unlocked_stage", ...)` upon curriculum graduation or stage-locked dataset collection.
  * `env.unwrapped.set_sensor_noise(enabled: bool) -> None`: called via `env.call("set_sensor_noise", ...)` to toggle sensory/friction randomization across dataset collection blocks without respawning MuJoCo workers.
  * `env.unwrapped.set_terminate_on_collision(enabled: bool) -> None`: toggles collision episode termination for multi-step wall-blocking world-model trajectories.
  * `env.reset(seed=..., options={"stage": stg, ...})`: supports deterministic stage selection plus optional `force_front_spawn` (visibility only), `force_lost_spawn`, and `disable_target_perturbations`.
* **Observation & Action Spaces:**
  * `observation_space`: `Box(low=-1.0, high=1.0, shape=(400,), dtype=np.float32)` (`[0, 1]` for `[0:398]` camera depth + RGB target mask + `270°` 2D LiDAR, `[-1, 1]` for `[398:400]` proprioception `[v_norm, steer_norm]`).
  * `action_space`: `Box(low=[v_min, -max_steering_angle], high=[v_max, max_steering_angle], shape=(2,), dtype=np.float32)`.
* **`info` Dict Keys:** `stage`, `unlocked_stage`, `target_dist`, `target_bearing`, `target_in_fov`, `min_lidar`, `collision`.

---

## 2. MJCF Model (`ackermann_follow/assets/ackbot.xml`)

* Matches `configs/robot_params.yaml` (`wheelbase = 0.30 m`, `track = 0.30 m`, `wheel_radius = 0.06 m`, `chassis_mass = 5.0 kg`, `4 × 0.40 kg` wheels, `following.target_distance = 1.00 m`).
* **Steering Hinge Clearance:** Front wheel steering hinges allow `±0.75 rad` (`~43°`) so the inner wheel reaches `41.84°` at `R_min = 0.485 m` without hitting joint limits or chassis corners.
* **Sensor Sites & Ray Ordering (`mujoco.mj_multiRay`):**
  * **Front Camera (`64` depth + `64` RGB mask rays):** Mounted at `(0.15, 0.00, 0.25) m`, `85°` HFOV, ordered **right-to-left** (`-42.5°` to `+42.5°`), clipped and normalized to `[0.15, 5.00] m`. The RGB target mask fills the detected human horizontal span `[i0..i1]`.
  * **Rear 2D LiDAR (`270` rays):** Mounted at `(-0.15, 0.00, 0.30) m` above the Level 3 top deck, `270°` (`-135°` to `+135°` centered on `+X`), clipped and normalized to `[0.10, 3.00] m`.
  * Floor sits in geom group `2` and robot collision geoms sit in group `1`; rays query group `0` (walls, obstacles, human walker) so beams never graze the floor or chassis.

---

## 3. 7-Stage Arenas, Reward & Sensory Randomization

* **Stages `1..7`:** Open arena (`500` steps) → Straight corridor (`450`) → Open-outer L-wall (`800`) → Walled L-corridor (`700`) → Dead-end wall-hug turnaround (`750`) → Dead-end middle walk turnaround (`750`) → Combined L-turn into dead-end (`950`). Stages 5 & 6 share `stage5_obstacles` (`2.40 m` clear road).
* **Reward & Safety Terms:** Distance Gaussian (`1.00 m` goal via `cfg.target_follow_distance`), dense + visibility-gated bearing alignment (with occluded `in_fov`), potential-based progress shaping, steering smoothness, bearing-gated reverse penalty, `-0.18` anti-freeze penalty when idling out of FOV, steep quadratic + linear clearance penalties (`0.62 m` LiDAR / `0.50 m` front camera non-human obstacles) to protect front corners before wheel impact, personal space penalty (`< 0.35 m`), and `-25.0` collision termination.
* **Training Domain Randomization (`sensor_noise=True`):** Gaussian range noise + sparse ray dropouts on LiDAR/camera, `±1°` LiDAR yaw roll, `1–3`-step RGB mask blink-outs + column jitter, state noise, and `±15%` floor friction variation per episode.

---

## 4. Replay & Dataset Contract (`SequenceReplayBuffer` & `scripts/collect_data.py`)

* Datasets are stored in sharded `float16` `.npz` directories (`manifest.json` + `shard_XXX.npz` + `dataset_report.json`) with lossless `next_obs` deduplication (`~126 MB` for `280k` transitions across 7 stages) and upcast transparently to `float32` on batch sampling.
* `collect_data.py` enforces explicit `episode_done = True` boundaries at the end of every `(source, stage)` block so sampled sequences never stitch across stages or behavior policies.
