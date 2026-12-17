import gymnasium as gym
import mujoco
import numpy as np
import torch

import ackermann_follow.envs  # noqa: F401
from ackermann_follow.ppo.actor_critic import ActorCritic
from scripts.eval_policy import load_policy, run_evaluation
from scripts.train_ppo import _EnvFactory


def test_env_spaces_and_gym_make():
    env = gym.make("AckermannFollow-v0")
    try:
        assert env.observation_space.shape == (400,)
        assert env.action_space.shape == (2,)
        obs, info = env.reset(seed=42)
        assert obs.shape == (400,)
        assert obs.dtype == np.float32
        assert env.observation_space.contains(obs)
        assert info["stage"] == 1
        assert "target_dist" in info and "target_in_fov" in info
    finally:
        env.close()


def test_ray_ordering_right_to_left_and_lidar_ccw():
    env = gym.make("AckermannFollow-v0")
    try:
        base = env.unwrapped
        base.reset(seed=7, options={"stage": 1})

        # Place robot cleanly at origin facing +X (yaw = 0)
        base.data.qpos[base._robot_free_qpos : base._robot_free_qpos + 3] = [0.0, 0.0, 0.0]
        base.data.qpos[base._robot_free_qpos + 3 : base._robot_free_qpos + 7] = [1.0, 0.0, 0.0, 0.0]

        # 1. Target far away (> 5m) -> open arena walls at ±8m are outside camera (5m) and LiDAR (3m)
        base.target.x = 6.5
        base.target.y = 0.0
        base._sync_human_mocap()
        mujoco.mj_forward(base.model, base.data)
        obs_empty, min_lidar_empty = base._get_obs()
        assert np.allclose(obs_empty[:64], 1.0, atol=1e-5)
        assert np.allclose(obs_empty[64:128], 0.0, atol=1e-5)
        assert np.allclose(obs_empty[128:398], 1.0, atol=1e-5)
        assert np.isclose(min_lidar_empty, base.cfg.lidar_range_max, atol=1e-5)

        # 2. Target on robot's RIGHT (-Y, ~ -25 deg from front) within 2.0m
        base.target.x = 1.6
        base.target.y = -0.8
        base.target.yaw = 0.0
        base._sync_human_mocap()
        mujoco.mj_forward(base.model, base.data)
        obs_right, _ = base._get_obs()
        cam_r = obs_right[:64]
        mask_r = obs_right[64:128]
        lidar_r = obs_right[128:398]
        # Camera rays 0..20 (right) must detect the target, while 43..63 (left) stay empty
        assert np.min(cam_r[:21]) < 0.5
        assert np.allclose(cam_r[43:], 1.0, atol=1e-5)
        assert np.max(mask_r[:21]) == 1.0
        assert np.allclose(mask_r[43:], 0.0, atol=1e-5)
        # 270-deg LiDAR (-135..+135): right front (-45..0 deg, idx 90..135) detects target, left (+15..+125 deg, idx 150..260) is empty
        assert np.min(lidar_r[90:135]) < 0.8
        assert np.allclose(lidar_r[150:260], 1.0, atol=1e-5)

        # 3. Target on robot's LEFT (+Y, ~ +25 deg from front) within 2.0m
        base.target.x = 1.6
        base.target.y = 0.8
        base._sync_human_mocap()
        mujoco.mj_forward(base.model, base.data)
        obs_left, _ = base._get_obs()
        cam_l = obs_left[:64]
        mask_l = obs_left[64:128]
        lidar_l = obs_left[128:398]
        assert np.min(cam_l[43:]) < 0.5
        assert np.allclose(cam_l[:21], 1.0, atol=1e-5)
        assert np.max(mask_l[43:]) == 1.0
        assert np.allclose(mask_l[:21], 0.0, atol=1e-5)
        # 270-deg LiDAR left front (0..+45 deg, idx 135..180) detects target, right (-125..-15 deg, idx 10..120) is empty
        assert np.min(lidar_l[135:180]) < 0.8
        assert np.allclose(lidar_l[10:120], 1.0, atol=1e-5)

        # 4. Rear 90-deg blind zone check: target directly BEHIND robot (-X) is outside 270-deg LiDAR & camera
        base.target.x = -1.5
        base.target.y = 0.0
        base._sync_human_mocap()
        mujoco.mj_forward(base.model, base.data)
        obs_behind, _ = base._get_obs()
        assert np.allclose(obs_behind[:64], 1.0, atol=1e-5)
        assert np.allclose(obs_behind[64:128], 0.0, atol=1e-5)
        assert np.allclose(obs_behind[128:398], 1.0, atol=1e-5)
    finally:
        env.close()


def test_ackermann_turning_and_inner_wheel_clearance():
    env = gym.make("AckermannFollow-v0")
    try:
        base = env.unwrapped
        env.reset(seed=10, options={"stage": 1})

        # Command max left steer (+0.553953 rad) and forward drive (0.60 m/s) for 25 steps (1.25s)
        action = np.array([0.60, base.cfg.max_steering_angle], dtype=np.float32)
        for _ in range(25):
            obs, _, terminated, _, _ = env.step(action)
            assert not terminated
            assert np.isfinite(obs).all()

        fl_angle = float(base.data.qpos[base._fl_steer_qpos])
        fr_angle = float(base.data.qpos[base._fr_steer_qpos])
        _, _, yaw, v_fwd, _ = base._get_robot_pose_and_vel()

        # Inner wheel (FL) turns sharper (~0.70-0.73 rad / >40 deg) than outer wheel (FR ~0.41-0.44 rad)
        assert fl_angle > 0.65
        assert fr_angle > 0.38
        assert fl_angle > fr_angle + 0.20
        assert yaw > 0.5
        assert v_fwd > 0.4
    finally:
        env.close()


def test_stage_switching_and_collision_termination():
    env = gym.make("AckermannFollow-v0")
    try:
        for stg in (1, 2, 3, 4, 5, 6, 7):
            obs, info = env.reset(seed=100 + stg, options={"stage": stg})
            assert info["stage"] == stg
            assert obs.shape == (400,)

        # Drive straight forward into Stage 3 L-wall (s3_lwall_a at x=2.80, y in [-2.3, 0.5])
        base = env.unwrapped
        base.reset(seed=5, options={"stage": 3})
        base.data.qpos[base._robot_free_qpos : base._robot_free_qpos + 3] = [1.8, -0.3, 0.0]
        base.data.qpos[base._robot_free_qpos + 3 : base._robot_free_qpos + 7] = [1.0, 0.0, 0.0, 0.0]
        mujoco.mj_forward(base.model, base.data)

        collided = False
        for _ in range(60):
            _, reward, terminated, _, info = env.step(np.array([0.80, 0.0], dtype=np.float32))
            if terminated:
                collided = True
                assert info["collision"] is True
                assert reward == -25.0
                break
        assert collided
    finally:
        env.close()


def test_human_overstep_does_not_terminate_and_stage2_fov_spawn():
    env = gym.make("AckermannFollow-v0")
    try:
        base = env.unwrapped

        # 1. Stage 3 (open L-wall) spans close and far pre-corner spawns with 800-step horizon
        dists = []
        for s in range(20):
            _, info = env.reset(seed=200 + s, options={"stage": 3})
            assert base.max_steps == 800
            assert info["target_in_fov"] is True
            dists.append(info["target_dist"])
        assert max(dists) - min(dists) > 1.0

        # 2. Stage 2 (straight corridor) has 450-step horizon, clears walls, and never turns around
        env.reset(seed=250, options={"stage": 2, "force_front_spawn": True, "disable_target_perturbations": True})
        assert base.max_steps == 450
        assert base._allow_reversals is False
        prev_tx = base.target.x
        for _ in range(450):
            base._step_human_target()
            assert abs(base.target.y) < 1.15
            assert base.target.x >= prev_tx - 1e-4
            prev_tx = base.target.x

        # 3. Human target stepping over robot must NOT terminate or physically stop robot
        env.reset(seed=42, options={"stage": 1})
        base.data.qpos[base._robot_free_qpos : base._robot_free_qpos + 3] = [0.0, 0.0, 0.0]
        base.data.qpos[base._robot_free_qpos + 3 : base._robot_free_qpos + 7] = [1.0, 0.0, 0.0, 0.0]
        base.target.x = 0.6
        base.target.y = 0.0
        base.target.speed = 0.0
        base._sync_human_mocap()
        mujoco.mj_forward(base.model, base.data)

        for _ in range(30):
            obs, _, terminated, _, info = env.step(np.array([0.80, 0.0], dtype=np.float32))
            assert not terminated
            assert info["collision"] is False
            assert np.isfinite(obs).all()

        rx, _, _, _, _ = base._get_robot_pose_and_vel()
        assert rx > 0.9

        # 4. Reversing away when far (> 1.0 m) earns less reward than driving forward toward target
        env.reset(seed=99, options={"stage": 4, "force_front_spawn": True})
        _, rew_rev, _, _, _ = env.step(np.array([-0.40, 0.0], dtype=np.float32))
        env.reset(seed=99, options={"stage": 4, "force_front_spawn": True})
        _, rew_fwd, _, _, _ = env.step(np.array([0.80, 0.0], dtype=np.float32))
        assert rew_fwd > rew_rev

        # 5. Stage 4 (L-turn inside corridor) trajectories never intersect walls across 700 steps
        env.reset(seed=12, options={"stage": 4, "force_front_spawn": True})
        base._adaptive_pacing = False
        for _ in range(700):
            base._step_human_target()
            tx, ty = base.target.x, base.target.y
            assert not (0.30 <= tx <= 5.90 and 0.98 <= ty <= 1.22)  # s4_corr_left_1
            assert not (0.30 <= tx <= 3.60 and -1.22 <= ty <= -0.98)  # s4_corr_right_1
            assert not (3.48 <= tx <= 3.72 and -3.30 <= ty <= -1.00)  # s4_corr_left_2
            assert not (5.68 <= tx <= 5.92 and -3.30 <= ty <= 1.20)  # s4_corr_right_2

        # 6. Bearing-gated reverse penalty: reversing toward a target behind has smaller penalty than away in front
        def _eval_rev_delta(tx: float) -> float:
            env.reset(seed=99, options={"stage": 1, "force_front_spawn": True})
            base.data.qpos[base._robot_free_qpos : base._robot_free_qpos + 3] = [0.0, 0.0, 0.0]
            base.data.qpos[base._robot_free_qpos + 3 : base._robot_free_qpos + 7] = [1.0, 0.0, 0.0, 0.0]
            base.target.x, base.target.y, base.target.speed = tx, 0.0, 0.0
            base._sync_human_mocap()
            mujoco.mj_forward(base.model, base.data)
            dist0, bear0, _ = base._compute_target_metrics()
            base._prev_dist_err = abs(dist0 - base.cfg.target_follow_distance)
            base._prev_abs_bearing = abs(bear0)
            _, rew_rev, _, _, _ = env.step(np.array([-0.40, 0.0], dtype=np.float32))

            env.reset(seed=99, options={"stage": 1, "force_front_spawn": True})
            base.data.qpos[base._robot_free_qpos : base._robot_free_qpos + 3] = [0.0, 0.0, 0.0]
            base.data.qpos[base._robot_free_qpos + 3 : base._robot_free_qpos + 7] = [1.0, 0.0, 0.0, 0.0]
            base.target.x, base.target.y, base.target.speed = tx, 0.0, 0.0
            base._sync_human_mocap()
            mujoco.mj_forward(base.model, base.data)
            dist0, bear0, _ = base._compute_target_metrics()
            base._prev_dist_err = abs(dist0 - base.cfg.target_follow_distance)
            base._prev_abs_bearing = abs(bear0)
            _, rew_stop, _, _, _ = env.step(np.array([0.0, 0.0], dtype=np.float32))
            return rew_rev - rew_stop

        assert _eval_rev_delta(-2.0) > _eval_rev_delta(2.0)
    finally:
        env.close()


def test_async_vector_env_spawn_rollout():
    factories = [
        _EnvFactory(
            auto_curriculum=True,
            start_stage=1,
            min_episodes_per_stage=40,
            stage_thresholds={1: 850.0, 2: 700.0, 3: 600.0},
            replay_previous_ratio=0.30,
            worker_threads=1,
        )
        for _ in range(2)
    ]
    vec_env = gym.vector.AsyncVectorEnv(
        factories,
        autoreset_mode=gym.vector.AutoresetMode.DISABLED,
        context="spawn",
    )
    try:
        obs, infos = vec_env.reset(seed=42)
        assert obs.shape == (2, 400)
        assert list(vec_env.get_attr("stage")) == [1, 1]

        vec_env.call("set_unlocked_stage", 3)
        assert list(vec_env.get_attr("unlocked_stage")) == [3, 3]

        actions = np.array([[0.4, 0.1], [0.4, -0.1]], dtype=np.float32)
        next_obs, rewards, terminateds, truncateds, step_infos = vec_env.step(actions)
        assert next_obs.shape == (2, 400)
        assert rewards.shape == (2,)
        assert terminateds.shape == (2,)
        assert truncateds.shape == (2,)
        assert "target_dist" in step_infos
    finally:
        vec_env.close()


def test_eval_policy_loads_checkpoint_and_runs(tmp_path):
    ckpt_path = tmp_path / "test_ckpt.pt"
    model = ActorCritic()
    torch.save({"step": 100, "unlocked_stage": 2, "model_state_dict": model.state_dict()}, ckpt_path)

    loaded_model, meta = load_policy(ckpt_path, device=torch.device("cpu"))
    assert meta["unlocked_stage"] == 2
    results = run_evaluation(
        model=loaded_model,
        stages=(1, 2),
        n_episodes=1,
        device=torch.device("cpu"),
        seed=42,
        render=False,
    )
    assert set(results.keys()) == {1, 2}
    for stg_res in results.values():
        assert stg_res["mean_length"] >= 1.0
        assert np.isfinite(stg_res["mean_reward"])


def test_stage5_dead_end_road_walk_past_and_cap_collision():
    env = gym.make("AckermannFollow-v0")
    try:
        base = env.unwrapped
        # Stage 5: human walks down dead end (> 3.5 m), turns 180 deg, and returns past car (< 0.0 m) cleanly
        obs, info = env.reset(seed=501, options={"stage": 5, "force_front_spawn": True, "disable_target_perturbations": True})
        assert info["stage"] == 5
        assert base.max_steps == 750
        assert obs.shape == (400,)

        # Human walks down dead end (> 3.5 m), turns 180 deg, and returns past car (< 0.0 m) cleanly
        max_x, min_x = -999.0, 999.0
        for _ in range(750):
            base._step_human_target()
            tx, ty = base.target.x, base.target.y
            max_x = max(max_x, tx)
            min_x = min(min_x, tx)
            # Never intersects dead-end side walls or end cap
            assert not (-1.00 <= tx <= 4.90 and 1.18 <= abs(ty) <= 1.42)
            assert not (4.68 <= tx <= 4.92 and abs(ty) <= 1.40)

        assert max_x > 3.5
        assert min_x < 0.0

        # Driving robot forward into dead-end cap at x=4.80 triggers collision termination
        env.reset(seed=502, options={"stage": 5, "force_front_spawn": True})
        base.data.qpos[base._robot_free_qpos : base._robot_free_qpos + 3] = [3.8, 0.0, 0.0]
        base.data.qpos[base._robot_free_qpos + 3 : base._robot_free_qpos + 7] = [1.0, 0.0, 0.0, 0.0]
        mujoco.mj_forward(base.model, base.data)

        collided = False
        for _ in range(60):
            _, reward, terminated, _, step_info = env.step(np.array([0.80, 0.0], dtype=np.float32))
            if terminated:
                collided = True
                assert step_info["collision"] is True
                assert reward == -25.0
                break
        assert collided
    finally:
        env.close()


def test_stage6_middle_dead_end_and_stage7_lturn_deadend():
    env = gym.make("AckermannFollow-v0")
    try:
        base = env.unwrapped

        # Stage 6: dead-end middle walk shares dead-end road and completes 180 return
        obs6, info6 = env.reset(seed=601, options={"stage": 6, "force_front_spawn": True, "disable_target_perturbations": True})
        assert info6["stage"] == 6
        assert base.max_steps == 750
        assert obs6.shape == (400,)
        base._adaptive_pacing = False
        max_x6, min_x6 = -999.0, 999.0
        for _ in range(750):
            base._step_human_target()
            tx, ty = base.target.x, base.target.y
            max_x6 = max(max_x6, tx)
            min_x6 = min(min_x6, tx)
            assert not (-1.00 <= tx <= 4.90 and 1.18 <= abs(ty) <= 1.42)
            assert not (4.68 <= tx <= 4.92 and abs(ty) <= 1.40)
        assert max_x6 > 3.5
        assert min_x6 < 0.0

        # Stage 7: Open -> L-Turn -> Dead-End Wing -> 180 back cleanly at nominal speed
        obs7, info7 = env.reset(seed=701, options={"stage": 7, "force_front_spawn": True, "disable_target_perturbations": True})
        assert info7["stage"] == 7
        assert base.max_steps == 950
        assert obs7.shape == (400,)
        base._adaptive_pacing = False
        max_x, min_x, min_y = -999.0, 999.0, 999.0
        for _ in range(950):
            base._step_human_target()
            tx, ty = base.target.x, base.target.y
            max_x = max(max_x, tx)
            min_x = min(min_x, tx)
            min_y = min(min_y, ty)
            # Clear of Stage 7 box walls
            assert not (2.50 <= tx <= 5.80 and 1.15 <= ty <= 1.35)
            assert not (5.60 <= tx <= 5.80 and -4.30 <= ty <= 1.35)
            assert not (2.20 <= tx <= 3.30 and -1.35 <= ty <= -1.15)
            assert not (3.20 <= tx <= 3.40 and -4.30 <= ty <= -1.15)
            assert not (3.20 <= tx <= 5.80 and -4.30 <= ty <= -4.10)

        assert max_x > 3.8
        assert min_y < -2.8
        assert min_x < 2.0

        # Driving robot into s7_deadend_cap at y=-4.20 triggers collision
        env.reset(seed=702, options={"stage": 7, "force_front_spawn": True})
        base.data.qpos[base._robot_free_qpos : base._robot_free_qpos + 3] = [4.5, -3.2, 0.0]
        base.data.qpos[base._robot_free_qpos + 3 : base._robot_free_qpos + 7] = [
            np.cos(-np.pi / 4.0),
            0.0,
            0.0,
            np.sin(-np.pi / 4.0),
        ]
        mujoco.mj_forward(base.model, base.data)

        collided = False
        for _ in range(60):
            _, reward, terminated, _, step_info = env.step(np.array([0.80, 0.0], dtype=np.float32))
            if terminated:
                collided = True
                assert step_info["collision"] is True
                assert reward == -25.0
                break
        assert collided
    finally:
        env.close()


def test_force_lost_spawn_anti_freeze_clearance_and_sensor_noise():
    env = gym.make("AckermannFollow-v0")
    env_noisy = gym.make("AckermannFollow-v0", sensor_noise=True)
    try:
        for stg in (1, 5, 6):
            obs, info = env.reset(seed=700 + stg, options={"stage": stg, "force_lost_spawn": True})
            assert np.all(np.isfinite(obs))
            assert info["target_in_fov"] is False

        # Compare idling out-of-FOV vs turning/moving toward target from identical lost state
        _, info_idle = env.reset(seed=710, options={"stage": 1, "force_lost_spawn": True})
        assert info_idle["target_in_fov"] is False
        _, r_idle, _, _, _ = env.step(np.array([0.0, 0.0], dtype=np.float32))

        _, info_move = env.reset(seed=710, options={"stage": 1, "force_lost_spawn": True})
        turn_steer = float(np.sign(info_move["target_bearing"]) * 0.5)
        _, r_move, _, _, _ = env.step(np.array([0.50, turn_steer], dtype=np.float32))

        assert r_idle < r_move

        # Sensor noise stays within observation bounds and perturbs raw readings
        obs_clean, _ = env.reset(seed=808, options={"stage": 3, "force_front_spawn": True})
        obs_noisy, _ = env_noisy.reset(seed=808, options={"stage": 3, "force_front_spawn": True})
        assert env_noisy.observation_space.contains(obs_noisy)
        assert not np.allclose(obs_clean, obs_noisy)

        # force_front_spawn preserves target perturbations unless disable_target_perturbations is set
        env.reset(seed=901, options={"stage": 3, "force_front_spawn": True})
        assert env.unwrapped._allow_pauses is True
        assert env.unwrapped._allow_reversals is True
        env.reset(
            seed=901,
            options={"stage": 3, "force_front_spawn": True, "disable_target_perturbations": True},
        )
        assert env.unwrapped._allow_pauses is False
        assert env.unwrapped._allow_reversals is False

        # Wall between robot and target at dist=0.80 m must NOT trigger wall-penetrating in_fov=True
        base = env.unwrapped
        env.reset(seed=902, options={"stage": 3, "force_front_spawn": True})
        base.data.qpos[base._robot_free_qpos : base._robot_free_qpos + 3] = [2.20, -0.50, 0.0]
        base.data.qpos[base._robot_free_qpos + 3 : base._robot_free_qpos + 7] = [1.0, 0.0, 0.0, 0.0]
        base.target.x = 3.10  # Directly behind s3_lwall_a (at x=2.80, dist=0.90 m)
        base.target.y = -0.50
        base._sync_human_mocap()
        mujoco.mj_forward(base.model, base.data)
        _, _, _, _, step_info_occ = env.step(np.array([0.0, 0.0], dtype=np.float32))
        assert step_info_occ["target_in_fov"] is False
    finally:
        env.close()
        env_noisy.close()


def test_non_terminating_wall_contact_physics():
    env = gym.make("AckermannFollow-v0", terminate_on_collision=False)
    try:
        base = env.unwrapped
        env.reset(seed=950, options={"stage": 5, "force_front_spawn": True, "disable_target_perturbations": True})
        # Place robot near dead-end cap at x=4.80 facing +X and drive forward continuously
        base.data.qpos[base._robot_free_qpos : base._robot_free_qpos + 3] = [4.2, 0.0, 0.0]
        base.data.qpos[base._robot_free_qpos + 3 : base._robot_free_qpos + 7] = [1.0, 0.0, 0.0, 0.0]
        mujoco.mj_forward(base.model, base.data)

        coll_steps = 0
        max_x = -999.0
        for _ in range(25):
            _, reward, terminated, truncated, step_info = env.step(np.array([0.80, 0.0], dtype=np.float32))
            assert terminated is False
            assert truncated is False
            rx, _, _, _, _ = base._get_robot_pose_and_vel()
            max_x = max(max_x, rx)
            if step_info["collision"]:
                coll_steps += 1
                assert reward == -25.0

        assert coll_steps >= 2
        assert max_x < 4.75
    finally:
        env.close()
