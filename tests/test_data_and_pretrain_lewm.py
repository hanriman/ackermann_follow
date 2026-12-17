import json

import gymnasium as gym
import numpy as np
import torch

import ackermann_follow.envs  # noqa: F401
from ackermann_follow.algos.registry import build_agent, load_agent
from ackermann_follow.buffers.rollout import RolloutBuffer
from ackermann_follow.buffers.sequence_replay import MixedReplaySampler, SequenceReplayBuffer
from ackermann_follow.config import get_robot_config
from ackermann_follow.engine.checkpoint import save_checkpoint
from ackermann_follow.engine.evaluator import evaluate_agent
from ackermann_follow.engine.runner import run_training
from scripts.collect_data import collect_dataset
from scripts.compare_runs import compare_runs, format_markdown_tables, parse_metrics_csv
from scripts.train import load_combined_config


def _test_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def test_sharded_float16_replay_stage_balanced_and_mixed_sampler(tmp_path):
    rng = np.random.default_rng(123)
    buf = SequenceReplayBuffer(
        capacity=120, obs_dim=400, act_dim=2, num_envs=2, device="cpu", obs_dtype=np.float16
    )

    obs = rng.uniform(0.0, 1.0, size=(2, 400)).astype(np.float32)
    for t in range(50):
        stg = 1 if t < 25 else 5
        ep_done = np.array([t in (12, 24, 37), t in (18, 24, 42)], dtype=np.float32)
        term = np.array([t == 12, t == 42], dtype=np.float32)
        next_obs = rng.uniform(0.0, 1.0, size=(2, 400)).astype(np.float32)
        buf.add(
            obs=obs,
            action=np.array([[0.3, 0.1], [-0.2, -0.3]], dtype=np.float32),
            reward=np.array([1.0, -0.5], dtype=np.float32),
            next_obs=next_obs,
            terminated=term,
            episode_done=ep_done,
            stage=stg,
            source_id=0 if stg == 1 else 1,
            in_fov=np.array([1, 0], dtype=np.uint8),
            target_dist=np.array([1.1, 2.4], dtype=np.float16),
            min_lidar=np.array([0.8, 0.4], dtype=np.float16),
        )
        # Keep non-done transitions contiguous with next_obs
        obs = next_obs.copy()
        for e in range(2):
            if ep_done[e] > 0.5:
                obs[e] = rng.uniform(0.0, 1.0, size=(400,)).astype(np.float32)

    shard_dir = buf.save_sharded(tmp_path / "sharded_ds", shard_size=40, obs_dtype="float16")
    assert (shard_dir / "manifest.json").exists()
    manifest = json.loads((shard_dir / "manifest.json").read_text())
    assert len(manifest["shards"]) == 3

    loaded = SequenceReplayBuffer.load(shard_dir, device="cpu")
    assert loaded.obs.dtype == np.float16
    assert len(loaded) == len(buf)
    assert np.allclose(loaded.obs[:50].astype(np.float32), buf.obs[:50].astype(np.float32), atol=1e-3)

    batch = loaded.sample_sequences(
        batch_size=16, horizon=20, rng=np.random.default_rng(7), stage_balanced=True
    )
    assert batch["obs"].dtype == torch.float32
    assert batch["obs"].shape == (20, 16, 400)
    assert batch["valid_mask"].shape == (20, 16)
    dones_np = batch["episode_dones"].numpy()
    mask_np = batch["valid_mask"].numpy()
    for b in range(16):
        done_idx = np.flatnonzero(dones_np[:-1, b] > 0.5)
        if len(done_idx) > 0:
            first_done = int(done_idx[0])
            assert np.all(mask_np[first_done + 1 :, b] == 0.0)

    online = SequenceReplayBuffer(capacity=80, obs_dim=400, act_dim=2, num_envs=2, device="cpu")
    mixer = MixedReplaySampler(offline_replay=loaded, online_replay=online, offline_ratio=0.5)
    b_only_off = mixer.sample_sequences(batch_size=10, horizon=20)
    assert b_only_off["obs"].shape == (20, 10, 400)

    for t in range(30):
        online.add(
            obs=np.zeros((2, 400), dtype=np.float32),
            action=np.zeros((2, 2), dtype=np.float32),
            reward=np.ones(2, dtype=np.float32),
            next_obs=np.zeros((2, 400), dtype=np.float32),
            terminated=np.zeros(2, dtype=np.float32),
            episode_done=np.zeros(2, dtype=np.float32),
            stage=7,
        )
    b_mixed = mixer.sample_sequences(batch_size=10, horizon=20)
    assert b_mixed["obs"].shape == (20, 10, 400)


def test_collect_dataset_wall_contact_and_offline_lewm_warm_start(tmp_path, monkeypatch):
    cfg = get_robot_config()
    temp_agent = build_agent(
        "gru_ppo", obs_dim=400, act_dim=2, algo_cfg={"gru_hidden_dim": 64}, robot_cfg=cfg
    )
    temp_ckpt = save_checkpoint(
        tmp_path / "temp_teacher.pt",
        temp_agent,
        step=10,
        unlocked_stage=3,
        config={"algorithm": {"gru_hidden_dim": 64}},
    )

    ds_dir = tmp_path / "mini_ds"
    collect_cfg = {
        "output_dir": str(ds_dir),
        "total_steps": 360,
        "stages": [1, 3, 5],
        "shard_size": 180,
        "obs_dtype": "float16",
        "num_envs": 2,
        "vec_env": "sync",
        "device": "cpu",
        "seed": 11,
        "sources": [
            {
                "name": "noisy_teacher",
                "kind": "checkpoint",
                "weight": 0.5,
                "terminate_on_collision": True,
                "checkpoint": str(temp_ckpt),
                "sensor_noise_prob": 0.5,
                "action_noise": {
                    "type": "ou_burst",
                    "ou_theta": 0.2,
                    "ou_sigma_v": 0.12,
                    "ou_sigma_steer": 0.12,
                    "burst_prob": 0.1,
                    "burst_min_steps": 3,
                    "burst_max_steps": 6,
                },
            },
            {
                "name": "exploratory_wall",
                "kind": "smooth_exploratory",
                "weight": 0.5,
                "terminate_on_collision": False,
                "sensor_noise_prob": 0.0,
                "primitive_min_steps": 4,
                "primitive_max_steps": 10,
                "uniform_random_prob": 0.25,
            },
        ],
    }
    saved_dir, report = collect_dataset(collect_cfg)
    assert saved_dir == ds_dir
    assert (ds_dir / "manifest.json").exists()
    assert (ds_dir / "dataset_report.json").exists()
    assert report["finite_check"] is True
    assert "terminated_transitions" in report
    assert set(report["per_stage"].keys()) == {"1", "3", "5"}
    stage_counts = [report["per_stage"][s]["transitions"] for s in ("1", "3", "5")]
    assert len(set(stage_counts)) == 1

    # Verify offline LeWM pretraining on sharded float16 dataset + warm-start into lewm_rl_modelfree
    lewm_cfg = load_combined_config("lewm", None, "configs/curriculum.yaml")
    monkeypatch.chdir(tmp_path)
    lewm_cfg["algorithm"].update(
        {
            "total_timesteps": 32,
            "num_envs": 2,
            "n_steps": 16,
            "batch_size": 8,
            "horizon": 4,
            "grad_steps_per_iter": 2,
            "latent_dim": 32,
            "planner_horizon": 2,
            "planner_samples": 16,
            "planner_elites": 4,
            "planner_iterations": 1,
            "stage_balanced": True,
        }
    )
    lewm_cfg["evaluation"] = {"eval_freq": 64, "n_eval_episodes": 1, "save_best_only": False}
    lewm_cfg["runtime"] = {"vec_env": "sync", "torch_threads": 1}
    lewm_cfg["device"] = "cpu"

    lewm_run = run_training(
        algo_name="lewm",
        cfg=lewm_cfg,
        exp_name="test_lewm_pretrain",
        seed=7,
        curriculum_flag=False,
        start_stage=1,
        dataset_path=str(saved_dir),
    )
    wm_ckpt = lewm_run / "checkpoints" / "latest_model.pt"
    assert wm_ckpt.exists()

    device = _test_device()
    ppo_cfg = {
        "policy_type": "ppo",
        "latent_dim": 32,
        "gru_hidden_dim": 32,
        "seq_len": 8,
        "n_epochs": 1,
        "num_mini_batches": 2,
        "jepa_aux_coef": 0.25,
        "use_recurrent_belief": False,
    }
    agent = build_agent(
        "lewm_rl_modelfree", obs_dim=400, act_dim=2, algo_cfg=ppo_cfg, robot_cfg=cfg
    ).to(device)
    agent.load_world_model_weights(str(wm_ckpt))

    opt = torch.optim.Adam([p for p in agent.parameters() if p.requires_grad], lr=3e-4)
    rb = RolloutBuffer(
        buffer_size=16, obs_dim=400, act_dim=2, device=device, num_envs=2, gru_hidden_dim=32
    )
    hx = agent.init_state(2, device=device)
    for t in range(16):
        step_obs = torch.rand((2, 400), dtype=torch.float32, device=device)
        next_step_obs = torch.rand((2, 400), dtype=torch.float32, device=device)
        act_t, logp_t, _, val_t, hx, raw_t = agent.get_action_and_value(
            step_obs, hx=hx, return_hidden=True, return_raw_action=True
        )
        ep_done = np.array([t == 5, t == 11], dtype=np.float32)
        rb.add(
            step_obs.cpu().numpy(),
            act_t.detach().cpu().numpy(),
            logp_t.detach().cpu().numpy(),
            np.ones(2, dtype=np.float32),
            ep_done,
            val_t.squeeze(-1).detach().cpu().numpy(),
            hidden=hx.squeeze(0).detach().cpu().numpy(),
            raw_action=raw_t.detach().cpu().numpy(),
            episode_done=ep_done,
            next_obs=next_step_obs.cpu().numpy(),
        )
        hx = agent.reset_state_mask(hx, ep_done > 0.5)
    last_val = agent.get_value(torch.rand((2, 400), device=device), hx=hx).squeeze(-1).detach().cpu().numpy()
    rb.compute_returns_and_advantages(last_val)
    metrics = agent.update_on_policy(rb, opt, ppo_cfg)
    assert all(np.isfinite(v) for v in metrics.values())

    ckpt_path = save_checkpoint(
        tmp_path / "lewm_pretrained_ppo.pt",
        agent,
        step=64,
        unlocked_stage=2,
        config={"algorithm": ppo_cfg},
    )
    reloaded, meta = load_agent(ckpt_path, device=device)
    assert meta["algo"] == "lewm_rl_modelfree"

    env = gym.make("AckermannFollow-v0")
    try:
        for mode in ("front", "lost"):
            res = evaluate_agent(
                reloaded,
                env,
                n_episodes_per_stage=1,
                stages=(1,),
                device=device,
                spawn_mode=mode,
            )
            assert res["spawn_mode"] == mode
            assert np.isfinite(res["mean_reward"])
            assert np.isfinite(res["mean_dist_err"]) and res["mean_dist_err"] >= 0.0
    finally:
        env.close()


def test_compare_runs_csv_and_markdown(tmp_path):
    run_dir = tmp_path / "exp_mock_lewm_ppo"
    (run_dir / "logs").mkdir(parents=True)
    (run_dir / "config.yaml").write_text("algo: lewm_rl_modelfree\n", encoding="utf-8")
    (run_dir / "logs" / "metrics.csv").write_text(
        "step,unlocked_stage,sps,eval_reward\n"
        "3072,1,120.5,\n"
        "73728,1,125.0,180.0\n"
        "147456,2,130.0,320.0\n"
        "294912,3,128.0,450.0\n",
        encoding="utf-8",
    )

    parsed = parse_metrics_csv(run_dir / "logs" / "metrics.csv")
    assert parsed["last_step"] == 294912
    assert parsed["max_unlocked"] == 3
    assert parsed["grad_steps"][2] == 147456
    assert parsed["grad_steps"][3] == 294912
    assert 4 not in parsed["grad_steps"]
    assert parsed["median_sps"] > 100.0

    results = compare_runs([run_dir], run_eval=False)
    assert len(results) == 1
    assert results[0]["algo"] == "lewm_rl_modelfree"
    md = format_markdown_tables(results, eval_modes=())
    assert "Curriculum Sample Efficiency" in md
    assert "lewm_rl_modelfree" in md
    assert "147k" in md
