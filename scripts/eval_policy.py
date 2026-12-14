#!/usr/bin/env python3
"""
Deterministic Evaluation & Interactive MuJoCo Viewer for ANY AckBot Checkpoint
(`gru_ppo`, `lewm`, `lewm_rl_modelfree`, `lewm_tdmpc2`, `hjepa_tdmpc2`, `hjepa_gru_ppo`).

Headless benchmark across all 7 stages:
    uv run python scripts/eval_policy.py --checkpoint outputs/experiments/.../checkpoints/best_model.pt --all-stages --episodes 5
    uv run python scripts/eval_policy.py --checkpoint outputs/experiments/.../checkpoints/best_model.pt --stages 1 5 6 --spawn-mode lost --episodes 5

Interactive 3D viewer (use `mjpython` on macOS Apple Silicon):
    uv run mjpython scripts/eval_policy.py --checkpoint outputs/experiments/.../checkpoints/best_model.pt --stage 2 --render
"""

from __future__ import annotations

import argparse
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

import ackermann_follow.envs  # noqa: F401
from ackermann_follow.algos.base import BaseAgent
from ackermann_follow.algos.registry import load_agent
from ackermann_follow.config import select_device
from ackermann_follow.engine.evaluator import evaluate_agent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate any trained AckBot policy/world-model")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint (.pt)")
    parser.add_argument(
        "--stage",
        type=int,
        default=None,
        choices=[1, 2, 3, 4, 5, 6, 7],
        help="Evaluate a single stage (1..7); omit to evaluate stages 1..4 (or pass --all-stages / --stages)",
    )
    parser.add_argument(
        "--stages",
        type=int,
        nargs="+",
        default=None,
        choices=[1, 2, 3, 4, 5, 6, 7],
        help="Explicit list of stages to evaluate (e.g. --stages 1 5 6)",
    )
    parser.add_argument("--all-stages", action="store_true", help="Evaluate all 7 curriculum stages (1..7)")
    parser.add_argument(
        "--spawn-mode",
        type=str,
        default="mixed",
        choices=["mixed", "front", "lost"],
        help="Reset spawn mode: 'mixed' (default env), 'front' (always visible), or 'lost' (behind-car recovery)",
    )
    parser.add_argument(
        "--no-planner",
        action="store_true",
        help="Disable MPPI planner (evaluate policy prior directly if supported)",
    )
    parser.add_argument("--episodes", type=int, default=3, help="Number of deterministic episodes per stage")
    parser.add_argument("--sensor-noise", action="store_true", default=False, help="Enable sensory noise during evaluation")
    parser.add_argument("--render", action="store_true", help="Open MuJoCo interactive viewer")
    parser.add_argument("--realtime", action="store_true", default=True)
    parser.add_argument("--no-realtime", action="store_false", dest="realtime")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "mps", "cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=5000, help="Base held-out evaluation seed (disjoint from val seed=1000)")
    return parser.parse_args()


def load_policy(checkpoint_path: str | Path, device: torch.device) -> tuple[BaseAgent, dict]:
    """Load any registered algorithm checkpoint (including legacy ActorCritic)."""
    return load_agent(checkpoint_path, device=device)


def run_evaluation(
    model,
    stages: tuple[int, ...],
    n_episodes: int,
    device: torch.device,
    seed: int = 5000,
    render: bool = False,
    realtime: bool = True,
    spawn_mode: str = "mixed",
    sensor_noise: bool = False,
) -> dict[int, dict[str, float]]:
    """Run deterministic policy rollouts across the requested curriculum stages."""
    render_mode = "human" if render else None
    env = gym.make("AckermannFollow-v0", render_mode=render_mode)
    try:
        metrics = evaluate_agent(
            agent=model,
            env=env,
            n_episodes_per_stage=n_episodes,
            stages=stages,
            device=device,
            seed=seed,
            render=render,
            realtime=realtime,
            spawn_mode=spawn_mode,
            sensor_noise=sensor_noise,
        )
        results: dict[int, dict[str, float]] = metrics["stage_breakdown"]
        for stg in stages:
            s = results[stg]
            print(
                f"Stage {stg} | Return: {s['mean_reward']:+7.2f} ± {s['std_reward']:5.2f} | "
                f"Len: {s['mean_length']:5.1f} | Dist: {s['mean_dist']:4.2f} m (MAE {s['mean_dist_err']:4.2f} m) | "
                f"FOV: {s['fov_rate'] * 100:5.1f}% | Coll: {s['collision_rate'] * 100:5.1f}%"
            )
        return results
    finally:
        env.close()


def main() -> None:
    args = parse_args()
    device = select_device(args.device)
    model, ckpt = load_policy(args.checkpoint, device=device)
    if args.no_planner and hasattr(model, "use_planner"):
        model.use_planner = False

    step = ckpt.get("step", "?")
    unlocked = ckpt.get("unlocked_stage", "?")
    algo = ckpt.get("algo", getattr(model, "algo_name", "gru_ppo"))
    planner_tag = f", planner={getattr(model, 'use_planner', 'n/a')}" if hasattr(model, "use_planner") else ""
    print(
        f"Loaded checkpoint: {args.checkpoint} "
        f"(algo={algo}, step={step}, unlocked_stage={unlocked}{planner_tag}, "
        f"spawn={args.spawn_mode}, sensor_noise={args.sensor_noise}, seed={args.seed}, device={device})"
    )

    if args.stages is not None:
        stages = tuple(args.stages)
    elif args.stage is not None:
        stages = (args.stage,)
    elif args.all_stages:
        stages = (1, 2, 3, 4, 5, 6, 7)
    else:
        stages = (1, 2, 3, 4)

    results = run_evaluation(
        model=model,
        stages=stages,
        n_episodes=args.episodes,
        device=device,
        seed=args.seed,
        render=args.render,
        realtime=args.realtime,
        spawn_mode=args.spawn_mode,
        sensor_noise=args.sensor_noise,
    )

    if len(results) > 1:
        comp_rew = float(np.mean([r["mean_reward"] for r in results.values()]))
        comp_err = float(np.mean([r["mean_dist_err"] for r in results.values()]))
        comp_fov = float(np.mean([r["fov_rate"] for r in results.values()]))
        comp_col = float(np.mean([r["collision_rate"] for r in results.values()]))
        stg_label = f"S{min(stages)}..S{max(stages)}" if len(stages) == (max(stages) - min(stages) + 1) else ",".join(f"S{s}" for s in stages)
        print("-" * 82)
        print(
            f"Composite ({stg_label}, {args.spawn_mode}) | Return: {comp_rew:+7.2f} | "
            f"MAE: {comp_err:4.2f} m | FOV: {comp_fov * 100:5.1f}% | Coll: {comp_col * 100:5.1f}%"
        )


if __name__ == "__main__":
    main()
