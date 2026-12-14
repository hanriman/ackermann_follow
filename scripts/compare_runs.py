#!/usr/bin/env python3
"""
Compare multiple AckBot experiment runs side-by-side:
  1. Curriculum sample efficiency (exact steps to unlock Stages 2..7 + mean SPS from metrics.csv)
  2. Deterministic multi-mode benchmarks (Mixed S1..S7, Front-Spawn S1..S7, Target-Lost S1/S5/S6)
     reporting Composite Return, |dist - 1.00 m| MAE, FOV %, and Collision % as Markdown tables.

Example:
  uv run python scripts/compare_runs.py \
    --runs outputs/experiments/exp_*_clean_1m_gru_ppo_s42 \
           outputs/experiments/exp_*_clean_1m_lewm_ppo_s42 \
           outputs/experiments/exp_*_clean_1m_hjepa_gru_ppo_s42 \
    --episodes 5 --device cpu
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import yaml

import ackermann_follow.envs  # noqa: F401
from ackermann_follow.algos.registry import load_agent
from ackermann_follow.config import select_device
from ackermann_follow.engine.evaluator import evaluate_agent


def parse_metrics_csv(csv_path: Path) -> dict[str, Any]:
    """Extract curriculum graduation steps, final step, unlocked stage, and median SPS."""
    grad_steps: dict[int, int] = {}
    sps_vals: list[float] = []
    last_step = 0
    max_unlocked = 1

    if not csv_path.exists():
        return {"last_step": 0, "max_unlocked": 1, "median_sps": 0.0, "grad_steps": grad_steps}

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                step = int(float(row["step"]))
                unlocked = int(float(row["unlocked_stage"]))
                sps = float(row.get("sps", 0.0) or 0.0)
            except (KeyError, ValueError):
                continue
            last_step = step
            if sps > 0:
                sps_vals.append(sps)
            if unlocked > max_unlocked:
                for stg in range(max_unlocked + 1, unlocked + 1):
                    grad_steps.setdefault(stg, step)
                max_unlocked = unlocked

    return {
        "last_step": last_step,
        "max_unlocked": max_unlocked,
        "median_sps": float(np.median(sps_vals)) if sps_vals else 0.0,
        "grad_steps": grad_steps,
    }


def resolve_checkpoint(run_dir: Path, prefer: str = "best_model.pt") -> Path | None:
    ckpt_dir = run_dir / "checkpoints"
    for name in (prefer, "best_model.pt", "latest_model.pt"):
        candidate = ckpt_dir / name
        if candidate.exists():
            return candidate
    return None


def compare_runs(
    run_dirs: list[Path],
    episodes: int = 10,
    eval_modes: tuple[str, ...] = ("mixed", "front", "lost"),
    device_str: str = "cpu",
    seed: int = 5000,
    run_eval: bool = True,
    checkpoint_name: str = "best_model.pt",
    checkpoint_names: tuple[str, ...] | None = None,
    sensor_noise: bool = False,
) -> list[dict[str, Any]]:
    device = select_device(device_str)
    records: list[dict[str, Any]] = []
    env = gym.make("AckermannFollow-v0") if run_eval else None
    ckpt_list = checkpoint_names if checkpoint_names else (checkpoint_name,)

    try:
        for run_dir in run_dirs:
            cfg_path = run_dir / "config.yaml"
            algo = "unknown"
            if cfg_path.exists():
                with open(cfg_path, "r", encoding="utf-8") as f:
                    data = yaml.safe_load(f) or {}
                    algo = str(data.get("algo", data.get("config", {}).get("algo", "unknown")))

            train_stats = parse_metrics_csv(run_dir / "logs" / "metrics.csv")
            for ckpt_target in ckpt_list:
                ckpt_path = resolve_checkpoint(run_dir, prefer=ckpt_target)
                eval_results: dict[str, Any] = {}

                if run_eval and env is not None and ckpt_path is not None:
                    agent, meta = load_agent(ckpt_path, device=device)
                    if algo == "unknown":
                        algo = str(meta.get("algo", getattr(agent, "algo_name", "unknown")))
                    for mode in eval_modes:
                        stages = (1, 5, 6) if mode == "lost" else (1, 2, 3, 4, 5, 6, 7)
                        eval_results[mode] = evaluate_agent(
                            agent=agent,
                            env=env,
                            n_episodes_per_stage=episodes,
                            stages=stages,
                            device=device,
                            seed=seed,
                            spawn_mode=mode,
                            sensor_noise=sensor_noise,
                        )

                label = (
                    f"{run_dir.name} ({Path(ckpt_target).stem})"
                    if len(ckpt_list) > 1
                    else run_dir.name
                )
                records.append(
                    {
                        "run_name": label,
                        "run_dir": str(run_dir),
                        "algo": algo,
                        "checkpoint": str(ckpt_path) if ckpt_path else None,
                        "checkpoint_name": ckpt_target,
                        "train": train_stats,
                        "eval": eval_results,
                    }
                )
    finally:
        if env is not None:
            env.close()

    return records


def format_markdown_tables(records: list[dict[str, Any]], eval_modes: tuple[str, ...]) -> str:
    lines: list[str] = []

    lines.append("### 1. Curriculum Sample Efficiency (Steps to Unlock Stage)")
    lines.append("")
    lines.append("| Run | Algo | Steps | Max Stg | Med SPS | S2 | S3 | S4 | S5 | S6 | S7 |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in records:
        tr = r["train"]
        gs = tr["grad_steps"]
        cells = [f"{gs[s] // 1000}k" if s in gs else "—" for s in range(2, 8)]
        lines.append(
            f"| `{r['run_name']}` | `{r['algo']}` | {tr['last_step']:,d} | S{tr['max_unlocked']} | "
            f"{tr['median_sps']:.0f} | " + " | ".join(cells) + " |"
        )
    lines.append("")

    for mode in eval_modes:
        if not any(mode in r["eval"] for r in records):
            continue
        title = {
            "mixed": "2. Mixed 7-Stage Benchmark (Standard Reset)",
            "front": "3. Front-Spawn 7-Stage Benchmark (`force_front_spawn=True`)",
            "lost": "4. Target-Lost Recovery Benchmark (Stages 1, 5, 6, `force_lost_spawn=True`)",
        }.get(mode, f"Benchmark ({mode})")
        stages = (1, 5, 6) if mode == "lost" else (1, 2, 3, 4, 5, 6, 7)

        lines.append(f"### {title}")
        lines.append("")
        stg_hdr = " | ".join(f"S{s}" for s in stages)
        stg_sep = " | ".join(":---:" for _ in stages)
        lines.append(
            f"| Run | Algo | Composite | Dist MAE | FOV | Coll | {stg_hdr} |"
        )
        lines.append(f"| :--- | :--- | :---: | :---: | :---: | :---: | {stg_sep} |")
        for r in records:
            ev = r["eval"].get(mode)
            if not ev:
                continue
            sb = ev["stage_breakdown"]
            stg_vals = " | ".join(f"{sb[s]['mean_reward']:+.1f}" for s in stages)
            lines.append(
                f"| `{r['run_name']}` | `{r['algo']}` | {ev['mean_reward']:+.2f} | "
                f"{ev['mean_dist_err']:.2f} m | {ev['target_in_fov_rate'] * 100:.1f}% | "
                f"{ev['collision_rate'] * 100:.1f}% | {stg_vals} |"
            )
        lines.append("")

    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare AckBot experiment runs side-by-side")
    parser.add_argument(
        "--runs",
        type=str,
        nargs="+",
        required=True,
        help="Experiment directory paths under outputs/experiments/",
    )
    parser.add_argument("--episodes", type=int, default=10, help="Deterministic episodes per stage")
    parser.add_argument(
        "--eval-modes",
        type=str,
        nargs="+",
        default=["mixed", "front", "lost"],
        choices=["mixed", "front", "lost"],
    )
    parser.add_argument("--checkpoint-name", type=str, default="best_model.pt")
    parser.add_argument(
        "--checkpoints",
        type=str,
        nargs="+",
        default=None,
        help="Evaluate multiple checkpoints per run (e.g. --checkpoints best_model.pt latest_model.pt)",
    )
    parser.add_argument("--sensor-noise", action="store_true", default=False, help="Enable sensory noise during eval")
    parser.add_argument("--no-eval", action="store_true", help="Only parse training metrics.csv")
    parser.add_argument("--device", type=str, default="cpu", choices=["auto", "mps", "cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=5000, help="Disjoint held-out test seed (val uses 1000)")
    parser.add_argument("--json-out", type=str, default=None, help="Optional JSON summary output path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dirs = [Path(p) for p in args.runs]
    modes = tuple(args.eval_modes)
    ckpt_names = tuple(args.checkpoints) if args.checkpoints else None
    records = compare_runs(
        run_dirs=run_dirs,
        episodes=args.episodes,
        eval_modes=modes,
        device_str=args.device,
        seed=args.seed,
        run_eval=not args.no_eval,
        checkpoint_name=args.checkpoint_name,
        checkpoint_names=ckpt_names,
        sensor_noise=args.sensor_noise,
    )
    print(format_markdown_tables(records, eval_modes=modes))
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(records, f, indent=2)
        print(f"Saved JSON comparison to {out_path}")


if __name__ == "__main__":
    main()
