#!/usr/bin/env python3
"""
Collect multi-quality, stage-balanced trajectory datasets into a sharded `SequenceReplayBuffer`
directory (or single `.npz`) for offline LeWM world-model pretraining & offline/O2O RL.

Examples:
  # Full 280k mixed-quality 7-stage dataset from YAML config
  uv run python scripts/collect_data.py --config configs/data_collection.yaml

  # Quick 14k smoke dataset (2k per stage)
  uv run python scripts/collect_data.py --config configs/data_collection.yaml --preset smoke

  # Legacy single-checkpoint or random collection (.npz)
  uv run python scripts/collect_data.py --steps 50000 --output outputs/datasets/mixed_7stage.npz
  uv run python scripts/collect_data.py --checkpoint <best_model.pt> --noise-std 0.25 --steps 50000
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from ackermann_follow.algos.registry import load_agent
from ackermann_follow.buffers.sequence_replay import SequenceReplayBuffer
from ackermann_follow.config import RobotConfig, configure_cpu_threads, get_robot_config, select_device
from ackermann_follow.engine.vec_env import build_vec_env


class _ActionNoiseController:
    """Per-environment action perturbation generator supporting Gaussian, OU, and OU+burst noise."""

    def __init__(
        self,
        num_envs: int,
        noise_cfg: dict[str, Any] | None,
        robot_cfg: RobotConfig,
        rng: np.random.Generator,
    ) -> None:
        self.num_envs = int(num_envs)
        self.cfg = noise_cfg or {"type": "none"}
        self.kind = str(self.cfg.get("type", "none")).lower()
        self.robot_cfg = robot_cfg
        self.rng = rng

        self.ou_state = np.zeros((self.num_envs, 2), dtype=np.float32)
        self.burst_rem = np.zeros(self.num_envs, dtype=np.int32)
        self.burst_val = np.zeros((self.num_envs, 2), dtype=np.float32)

    def reset_mask(self, mask: np.ndarray) -> None:
        m = np.asarray(mask, dtype=bool)
        if not np.any(m):
            return
        self.ou_state[m] = 0.0
        self.burst_rem[m] = 0
        self.burst_val[m] = 0.0

    def reset_all(self) -> None:
        self.ou_state.fill(0.0)
        self.burst_rem.fill(0)
        self.burst_val.fill(0.0)

    def apply(self, actions: np.ndarray) -> np.ndarray:
        out = actions.astype(np.float32, copy=True)
        if self.kind == "none":
            return out

        if self.kind == "gaussian":
            std_v = float(self.cfg.get("std_v", 0.0))
            std_s = float(self.cfg.get("std_steer", 0.0))
            if std_v > 0.0:
                out[:, 0] += self.rng.normal(0.0, std_v, size=self.num_envs).astype(np.float32)
            if std_s > 0.0:
                out[:, 1] += self.rng.normal(0.0, std_s, size=self.num_envs).astype(np.float32)
        elif self.kind in ("ou", "ou_burst"):
            theta = float(self.cfg.get("ou_theta", 0.20))
            sig_v = float(self.cfg.get("ou_sigma_v", 0.12))
            sig_s = float(self.cfg.get("ou_sigma_steer", 0.12))
            eps = self.rng.normal(0.0, 1.0, size=(self.num_envs, 2)).astype(np.float32)
            self.ou_state[:, 0] += -theta * self.ou_state[:, 0] + sig_v * eps[:, 0]
            self.ou_state[:, 1] += -theta * self.ou_state[:, 1] + sig_s * eps[:, 1]
            out += self.ou_state

            if self.kind == "ou_burst":
                burst_prob = float(self.cfg.get("burst_prob", 0.04))
                min_steps = int(self.cfg.get("burst_min_steps", 5))
                max_steps = int(self.cfg.get("burst_max_steps", 14))
                for i in range(self.num_envs):
                    if self.burst_rem[i] > 0:
                        out[i] += self.burst_val[i]
                        self.burst_rem[i] -= 1
                    elif float(self.rng.random()) < burst_prob:
                        self.burst_rem[i] = int(self.rng.integers(min_steps, max_steps + 1))
                        # Deliberate steering/speed excursion (including occasional reverse/brake)
                        dv = float(self.rng.uniform(-0.55, 0.35))
                        ds = float(self.rng.choice([-1.0, 1.0]) * self.rng.uniform(0.25, 0.55))
                        self.burst_val[i] = [dv, ds]
                        out[i] += self.burst_val[i]
                        self.burst_rem[i] -= 1

        out[:, 0] = np.clip(out[:, 0], self.robot_cfg.v_min, self.robot_cfg.v_max)
        out[:, 1] = np.clip(
            out[:, 1], -self.robot_cfg.max_steering_angle, self.robot_cfg.max_steering_angle
        )
        return out


class _SmoothExploratoryController:
    """Piecewise-smooth Ackermann maneuver primitives mixed with uniform random actions."""

    def __init__(
        self,
        num_envs: int,
        source_cfg: dict[str, Any],
        robot_cfg: RobotConfig,
        rng: np.random.Generator,
    ) -> None:
        self.num_envs = int(num_envs)
        self.min_steps = int(source_cfg.get("primitive_min_steps", 8))
        self.max_steps = int(source_cfg.get("primitive_max_steps", 30))
        self.uniform_prob = float(source_cfg.get("uniform_random_prob", 0.25))
        self.robot_cfg = robot_cfg
        self.rng = rng

        self.rem_steps = np.zeros(self.num_envs, dtype=np.int32)
        self.target_act = np.zeros((self.num_envs, 2), dtype=np.float32)
        self.cur_act = np.zeros((self.num_envs, 2), dtype=np.float32)

    def reset_mask(self, mask: np.ndarray) -> None:
        m = np.asarray(mask, dtype=bool)
        if not np.any(m):
            return
        self.rem_steps[m] = 0
        self.cur_act[m] = 0.0

    def reset_all(self) -> None:
        self.rem_steps.fill(0)
        self.cur_act.fill(0.0)

    def _sample_primitive(self) -> np.ndarray:
        mode = float(self.rng.random())
        s_max = self.robot_cfg.max_steering_angle
        if mode < 0.50:
            # Forward arc / sweep
            v = float(self.rng.uniform(0.18, self.robot_cfg.v_max))
            steer = float(self.rng.uniform(-s_max, s_max))
        elif mode < 0.80:
            # Reverse K-turn arc
            v = float(self.rng.uniform(self.robot_cfg.v_min, -0.08))
            steer = float(self.rng.choice([-1.0, 1.0]) * self.rng.uniform(0.20, s_max))
        else:
            # Slow crawl / stop-and-steer
            v = float(self.rng.uniform(-0.12, 0.22))
            steer = float(self.rng.uniform(-s_max, s_max))
        return np.array([v, steer], dtype=np.float32)

    def sample(self) -> np.ndarray:
        out = np.empty((self.num_envs, 2), dtype=np.float32)
        s_max = self.robot_cfg.max_steering_angle
        for i in range(self.num_envs):
            if float(self.rng.random()) < self.uniform_prob:
                out[i, 0] = float(self.rng.uniform(self.robot_cfg.v_min, self.robot_cfg.v_max))
                out[i, 1] = float(self.rng.uniform(-s_max, s_max))
                continue
            if self.rem_steps[i] <= 0:
                self.rem_steps[i] = int(self.rng.integers(self.min_steps, self.max_steps + 1))
                self.target_act[i] = self._sample_primitive()
            # Smooth first-order ramp toward primitive target
            self.cur_act[i] = 0.75 * self.cur_act[i] + 0.25 * self.target_act[i]
            out[i] = self.cur_act[i]
            self.rem_steps[i] -= 1
        out[:, 0] = np.clip(out[:, 0], self.robot_cfg.v_min, self.robot_cfg.v_max)
        out[:, 1] = np.clip(out[:, 1], -s_max, s_max)
        return out


def _validate_and_load_agent(ckpt_path: str | Path, obs_dim: int, device: torch.device):
    agent, meta = load_agent(ckpt_path, device=device)
    with torch.no_grad():
        state = agent.init_state(1, device=device)
        dummy = torch.zeros((1, obs_dim), dtype=torch.float32, device=device)
        try:
            act, _ = agent.act(dummy, state=state, deterministic=True)
        except Exception as exc:
            raise ValueError(
                f"Checkpoint {ckpt_path} is incompatible with {obs_dim}-D observations: {exc}"
            ) from exc
        if act.shape != (1, 2):
            raise ValueError(f"Checkpoint {ckpt_path} returned unexpected action shape {act.shape}.")
    return agent, meta


def compute_dataset_report(
    buf: SequenceReplayBuffer,
    source_names: dict[int, str],
    saved_path: Path,
) -> dict[str, Any]:
    """Compute comprehensive per-stage and per-source dataset coverage and health metrics."""
    order = buf._ordered_time_indices()
    obs = buf.obs[order]
    actions = buf.actions[order]
    rewards = buf.rewards[order]
    terms = buf.terminateds[order]
    ep_dones = buf.episode_dones[order]
    stages = buf.stages[order]
    src_ids = buf.source_ids[order]
    in_fov = buf.in_fov[order]
    t_dist = buf.target_dist[order].astype(np.float32)

    flat_rew = rewards.reshape(-1)
    flat_act = actions.reshape(-1, actions.shape[-1])
    flat_terms = terms.reshape(-1) > 0.5
    flat_dones = ep_dones.reshape(-1) > 0.5
    flat_stages = stages.reshape(-1)
    flat_sources = src_ids.reshape(-1)
    flat_fov = in_fov.reshape(-1) > 0
    flat_dist = t_dist.reshape(-1)

    total_transitions = int(flat_rew.size)
    total_episodes = int(np.sum(flat_dones))
    flat_coll = flat_terms | (flat_rew <= -20.0)
    total_collisions = int(np.sum(flat_coll))
    total_terminated = int(np.sum(flat_terms))
    finite_obs = bool(np.isfinite(obs).all())
    finite_act = bool(np.isfinite(flat_act).all())
    finite_rew = bool(np.isfinite(flat_rew).all())

    if saved_path.is_dir():
        disk_bytes = sum(p.stat().st_size for p in saved_path.rglob("*") if p.is_file())
    else:
        disk_bytes = saved_path.stat().st_size if saved_path.exists() else 0

    def _subset_stats(mask: np.ndarray) -> dict[str, Any]:
        n = int(np.sum(mask))
        if n == 0:
            return {"transitions": 0}
        eps = int(np.sum(flat_dones[mask]))
        cols = int(np.sum(flat_coll[mask]))
        terms = int(np.sum(flat_terms[mask]))
        r = flat_rew[mask]
        a = flat_act[mask]
        return {
            "transitions": n,
            "episodes": eps,
            "mean_episode_len": round(n / max(1, eps), 1),
            "collision_transitions": cols,
            "terminated_transitions": terms,
            "collision_episode_rate": round(cols / max(1, eps), 4),
            "in_fov_rate": round(float(np.mean(flat_fov[mask])), 4),
            "reverse_action_rate": round(float(np.mean(a[:, 0] < -0.02)), 4),
            "steer_abs_mean": round(float(np.mean(np.abs(a[:, 1]))), 4),
            "mean_target_dist": round(float(np.mean(flat_dist[mask])), 3),
            "mean_reward": round(float(np.mean(r)), 4),
        }

    per_stage = {
        str(int(s)): _subset_stats(flat_stages == s) for s in sorted(np.unique(flat_stages))
    }
    per_source = {
        source_names.get(int(sid), f"source_{int(sid)}"): _subset_stats(flat_sources == sid)
        for sid in sorted(np.unique(flat_sources))
    }

    report: dict[str, Any] = {
        "path": str(saved_path),
        "total_transitions": total_transitions,
        "total_episodes": total_episodes,
        "mean_episode_len": round(total_transitions / max(1, total_episodes), 1),
        "collision_transitions": total_collisions,
        "terminated_transitions": total_terminated,
        "collision_episode_rate": round(total_collisions / max(1, total_episodes), 4),
        "in_fov_rate": round(float(np.mean(flat_fov)), 4),
        "reverse_action_rate": round(float(np.mean(flat_act[:, 0] < -0.02)), 4),
        "steer_abs_mean": round(float(np.mean(np.abs(flat_act[:, 1]))), 4),
        "reward_quantiles": {
            "min": round(float(np.min(flat_rew)), 4),
            "p5": round(float(np.percentile(flat_rew, 5)), 4),
            "p50": round(float(np.percentile(flat_rew, 50)), 4),
            "p95": round(float(np.percentile(flat_rew, 95)), 4),
            "max": round(float(np.max(flat_rew)), 4),
        },
        "finite_check": bool(finite_obs and finite_act and finite_rew),
        "obs_dtype": str(buf.obs_dtype),
        "disk_mb": round(disk_bytes / (1024 * 1024), 2),
        "per_stage": per_stage,
        "per_source": per_source,
    }
    return report


def collect_dataset(cfg: dict[str, Any]) -> tuple[Path, dict[str, Any]]:
    """Run multi-source, stage-balanced trajectory collection and save dataset + report."""
    robot_cfg = get_robot_config()
    total_steps = int(cfg.get("total_steps", 280_000))
    stages = [int(s) for s in cfg.get("stages", [1, 2, 3, 4, 5, 6, 7])]
    num_envs = int(cfg.get("num_envs", 6))
    vec_env_mode = str(cfg.get("vec_env", "async")).lower()
    seed = int(cfg.get("seed", 77))
    obs_dtype = str(cfg.get("obs_dtype", "float16"))
    shard_size = int(cfg.get("shard_size", 70_000))
    output_path = Path(cfg.get("output_dir") or cfg.get("output") or "outputs/datasets/ackbot_7stage_mixed")
    sources = list(cfg.get("sources", []))
    if not sources:
        raise ValueError("Collection config must define at least one entry under `sources`.")

    configure_cpu_threads(num_threads="auto", num_envs=num_envs, vec_env=vec_env_mode)
    device = select_device(cfg.get("device", "cpu"))
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    # Normalize source weights and compute exact per-(source, stage) step quotas
    weights = np.array([float(s.get("weight", 1.0)) for s in sources], dtype=np.float64)
    weights = weights / weights.sum()

    # Plan vectorized step counts (each vec step produces `num_envs` transitions)
    n_stages = len(stages)
    plan: list[tuple[int, dict[str, Any], int, int]] = []  # (source_id, source_cfg, stage, vec_steps)
    total_vec_steps = 0
    for src_id, (src_cfg, w) in enumerate(zip(sources, weights)):
        src_transitions = max(num_envs * n_stages, int(round(total_steps * w)))
        trans_per_stage = max(num_envs, src_transitions // n_stages)
        vec_steps_per_stage = max(1, (trans_per_stage + num_envs - 1) // num_envs)
        for stg in stages:
            plan.append((src_id, src_cfg, stg, vec_steps_per_stage))
            total_vec_steps += vec_steps_per_stage

    # Pre-validate & cache all referenced checkpoints before spawning MuJoCo workers
    agent_cache: dict[str, Any] = {}
    for src_cfg in sources:
        kind = str(src_cfg.get("kind", "random")).lower()
        if kind == "checkpoint":
            p = str(src_cfg["checkpoint"])
            if p not in agent_cache:
                agent_cache[p], _ = _validate_and_load_agent(p, robot_cfg.obs_dim, device)
        elif kind == "checkpoint_pool":
            ckpts = list(src_cfg.get("checkpoints", []))
            if not ckpts:
                raise ValueError(f"Source {src_cfg.get('name')!r} has empty `checkpoints` list.")
            for p in ckpts:
                if str(p) not in agent_cache:
                    agent_cache[str(p)], _ = _validate_and_load_agent(p, robot_cfg.obs_dim, device)

    env = build_vec_env(
        num_envs=num_envs,
        vec_env_mode=vec_env_mode,
        auto_curriculum=False,
        start_stage=stages[0],
        sensor_noise=False,
    )
    t_start = time.time()
    source_names = {i: str(s.get("name", f"source_{i}")) for i, s in enumerate(sources)}

    try:
        obs_dim = env.single_observation_space.shape[0]
        act_dim = env.single_action_space.shape[0]
        buf = SequenceReplayBuffer(
            capacity=total_vec_steps * num_envs,
            obs_dim=obs_dim,
            act_dim=act_dim,
            num_envs=num_envs,
            device="cpu",
            obs_dtype=obs_dtype,
        )

        print("=" * 72)
        print("      ACKBOT MULTI-QUALITY DATASET COLLECTION")
        print("=" * 72)
        print(f"Output           : {output_path}")
        print(f"Target Steps     : ~{total_vec_steps * num_envs:,} ({num_envs} {vec_env_mode} envs, {obs_dtype})")
        print(f"Stages           : {stages}")
        print(f"Sources          : {[(source_names[i], round(float(w), 2)) for i, w in enumerate(weights)]}")
        print("=" * 72)

        collected_steps = 0
        block_seed = seed
        for block_idx, (src_id, src_cfg, stg, block_vec_steps) in enumerate(plan):
            kind = str(src_cfg.get("kind", "random")).lower()
            noise_prob = float(src_cfg.get("sensor_noise_prob", 0.0))

            # Split block into clean / noisy sub-blocks when long enough; for short smoke blocks,
            # alternate clean vs noisy across blocks so episode continuity isn't chopped in half.
            sub_blocks: list[tuple[bool, int]] = []
            if noise_prob <= 0.0:
                sub_blocks.append((False, block_vec_steps))
            elif noise_prob >= 1.0:
                sub_blocks.append((True, block_vec_steps))
            elif block_vec_steps < 300:
                sub_blocks.append((bool(block_idx % 2 == 1), block_vec_steps))
            else:
                noisy_steps = max(1, int(round(block_vec_steps * noise_prob)))
                clean_steps = max(0, block_vec_steps - noisy_steps)
                if clean_steps > 0:
                    sub_blocks.append((False, clean_steps))
                sub_blocks.append((True, noisy_steps))

            # Choose agent for this block
            if kind == "checkpoint":
                agent = agent_cache[str(src_cfg["checkpoint"])]
            elif kind == "checkpoint_pool":
                ckpts = [str(p) for p in src_cfg["checkpoints"]]
                agent = agent_cache[ckpts[(block_idx + stg) % len(ckpts)]]
            else:
                agent = None

            noise_ctrl = _ActionNoiseController(
                num_envs=num_envs,
                noise_cfg=src_cfg.get("action_noise"),
                robot_cfg=robot_cfg,
                rng=rng,
            )
            expl_ctrl = (
                _SmoothExploratoryController(
                    num_envs=num_envs, source_cfg=src_cfg, robot_cfg=robot_cfg, rng=rng
                )
                if kind == "smooth_exploratory"
                else None
            )

            term_on_coll = bool(src_cfg.get("terminate_on_collision", True))
            for noisy_flag, sub_steps in sub_blocks:
                env.call("set_unlocked_stage", stg)
                env.call("set_sensor_noise", noisy_flag)
                env.call("set_terminate_on_collision", term_on_coll)
                block_seed += 1
                obs, _ = env.reset(seed=block_seed, options={"stage": stg})
                state = agent.init_state(num_envs, device=device) if agent is not None else None
                noise_ctrl.reset_all()
                if expl_ctrl is not None:
                    expl_ctrl.reset_all()

                for step_i in range(sub_steps):
                    if kind == "smooth_exploratory" and expl_ctrl is not None:
                        actions = expl_ctrl.sample()
                    elif agent is None:
                        actions = np.stack(
                            [env.single_action_space.sample() for _ in range(num_envs)]
                        ).astype(np.float32)
                    else:
                        with torch.no_grad():
                            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
                            act_t, state = agent.act(obs_t, state=state, deterministic=True)
                            actions = act_t.cpu().numpy()
                        actions = noise_ctrl.apply(actions)

                    next_obs, rewards, terminateds, truncateds, step_infos = env.step(actions)
                    dones_ep = np.logical_or(terminateds, truncateds)

                    # Force a clean episode boundary on the last step of every (source, stage, noise) block
                    # so sequences never stitch across different stages or behavior sources.
                    is_block_end = step_i == (sub_steps - 1)
                    stored_ep_dones = np.ones_like(dones_ep, dtype=bool) if is_block_end else dones_ep

                    in_fov_arr = np.asarray(
                        step_infos.get("target_in_fov", np.zeros(num_envs)), dtype=np.uint8
                    )
                    dist_arr = np.asarray(
                        step_infos.get("target_dist", np.zeros(num_envs)), dtype=np.float16
                    )
                    lidar_arr = np.asarray(
                        step_infos.get("min_lidar", np.full(num_envs, 3.0)), dtype=np.float16
                    )

                    buf.add(
                        obs=obs,
                        action=actions,
                        reward=rewards,
                        next_obs=next_obs,
                        terminated=terminateds,
                        episode_done=stored_ep_dones,
                        stage=stg,
                        source_id=src_id,
                        in_fov=in_fov_arr,
                        target_dist=dist_arr,
                        min_lidar=lidar_arr,
                    )
                    collected_steps += num_envs
                    obs = next_obs

                    if (not is_block_end) and np.any(dones_ep):
                        obs, _ = env.reset(options={"reset_mask": dones_ep, "stage": stg})
                        if agent is not None:
                            state = agent.reset_state_mask(state, dones_ep)
                        noise_ctrl.reset_mask(dones_ep)
                        if expl_ctrl is not None:
                            expl_ctrl.reset_mask(dones_ep)

            elapsed = max(1e-6, time.time() - t_start)
            sps = int(collected_steps / elapsed)
            print(
                f"[{block_idx + 1:2d}/{len(plan):2d}] Source={source_names[src_id]:<15s} "
                f"Stage={stg} | Total={collected_steps:7,d} | {sps:4,d} SPS"
            )

        if output_path.suffix == ".npz":
            saved = buf.save(output_path)
            report_path = output_path.with_suffix(".report.json")
        else:
            saved = buf.save_sharded(
                output_path,
                shard_size=shard_size,
                obs_dtype=obs_dtype,
                metadata={"source_names": source_names, "stages": stages, "seed": seed},
            )
            report_path = saved / "dataset_report.json"

        report = compute_dataset_report(buf, source_names=source_names, saved_path=saved)
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

        print("-" * 72)
        print(
            f"Saved {report['total_transitions']:,d} transitions ({report['total_episodes']:,d} eps, "
            f"{report['disk_mb']:.2f} MB, finite={report['finite_check']}) -> {saved}"
        )
        print(
            f"Overall: CollEp={report['collision_episode_rate'] * 100:.1f}% | "
            f"FOV={report['in_fov_rate'] * 100:.1f}% | "
            f"Rev={report['reverse_action_rate'] * 100:.1f}% | "
            f"Rew(p5/p50/p95)={report['reward_quantiles']['p5']:.2f}/"
            f"{report['reward_quantiles']['p50']:.2f}/{report['reward_quantiles']['p95']:.2f}"
        )
        print(f"Report written to: {report_path}")
        print("=" * 72)
        return saved, report
    finally:
        env.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect AckBot multi-quality, stage-balanced dataset for LeWM / TD-MPC2"
    )
    parser.add_argument("--config", type=str, default=None, help="Path to YAML collection config")
    parser.add_argument(
        "--preset",
        type=str,
        default=None,
        choices=["smoke"],
        help="Optional quick preset ('smoke' = 14,000 steps across all 7 stages)",
    )
    parser.add_argument("--steps", type=int, default=None, help="Override total transitions")
    parser.add_argument("--num-envs", type=int, default=None, help="Override parallel environments")
    parser.add_argument("--vec-env", type=str, default=None, choices=["sync", "async"])
    parser.add_argument("--checkpoint", type=str, default=None, help="Legacy single-checkpoint mode")
    parser.add_argument("--noise-std", type=float, default=0.25, help="Action noise std in legacy mode")
    parser.add_argument(
        "--stages",
        type=int,
        nargs="+",
        default=None,
        choices=[1, 2, 3, 4, 5, 6, 7],
    )
    parser.add_argument("--output", type=str, default=None, help="Output directory or `.npz` path")
    parser.add_argument("--obs-dtype", type=str, default=None, choices=["float16", "float32"])
    parser.add_argument("--shard-size", type=int, default=None, help="Transitions per shard")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument("--device", type=str, default=None, choices=["auto", "mps", "cpu", "cuda"])
    return parser.parse_args()


def build_collection_config(args: argparse.Namespace) -> dict[str, Any]:
    if args.config is not None:
        with open(args.config, "r", encoding="utf-8") as f:
            cfg: dict[str, Any] = yaml.safe_load(f) or {}
    else:
        # Backward-compatible CLI mode without YAML config
        src: dict[str, Any]
        if args.checkpoint is not None:
            src = {
                "name": "policy",
                "kind": "checkpoint",
                "weight": 1.0,
                "checkpoint": args.checkpoint,
                "sensor_noise_prob": 0.0,
                "action_noise": {
                    "type": "gaussian",
                    "std_v": float(args.noise_std),
                    "std_steer": float(args.noise_std),
                },
            }
        else:
            src = {
                "name": "exploratory",
                "kind": "smooth_exploratory",
                "weight": 1.0,
                "sensor_noise_prob": 0.0,
                "primitive_min_steps": 8,
                "primitive_max_steps": 24,
                "uniform_random_prob": 0.50,
            }
        cfg = {
            "output_dir": "outputs/datasets/ackbot_7stage.npz",
            "total_steps": 40960,
            "stages": [1, 2, 3, 4, 5, 6, 7],
            "num_envs": 4,
            "vec_env": "sync",
            "obs_dtype": "float32",
            "device": "auto",
            "seed": 77,
            "sources": [src],
        }

    if args.preset == "smoke":
        cfg["total_steps"] = 14000
        cfg["shard_size"] = 7000
        if args.output is None:
            cfg["output_dir"] = "outputs/datasets/smoke_7stage_14k"

    if args.steps is not None:
        cfg["total_steps"] = int(args.steps)
    if args.num_envs is not None:
        cfg["num_envs"] = int(args.num_envs)
    if args.vec_env is not None:
        cfg["vec_env"] = args.vec_env
    if args.stages is not None:
        cfg["stages"] = [int(s) for s in args.stages]
    if args.output is not None:
        cfg["output_dir"] = args.output
    if args.obs_dtype is not None:
        cfg["obs_dtype"] = args.obs_dtype
    if args.shard_size is not None:
        cfg["shard_size"] = int(args.shard_size)
    if args.seed is not None:
        cfg["seed"] = int(args.seed)
    if args.device is not None:
        cfg["device"] = args.device
    return cfg


def main() -> None:
    args = parse_args()
    cfg = build_collection_config(args)
    collect_dataset(cfg)


if __name__ == "__main__":
    main()
