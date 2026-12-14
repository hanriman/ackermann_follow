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
from ackermann_follow.models.world_models.hjepa import HJEPAWorldModel
from ackermann_follow.planners.mppi import HierarchicalMPPIPlanner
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
        capacity=120, obs_dim=490, act_dim=2, num_envs=2, device="cpu", obs_dtype=np.float16
    )

    obs = rng.uniform(0.0, 1.0, size=(2, 490)).astype(np.float32)
    for t in range(50):
        stg = 1 if t < 25 else 5
        ep_done = np.array([t in (12, 24, 37), t in (18, 24, 42)], dtype=np.float32)
        term = np.array([t == 12, t == 42], dtype=np.float32)
        next_obs = rng.uniform(0.0, 1.0, size=(2, 490)).astype(np.float32)
        buf.add(
            obs=obs,
            action=np.array([[0.3, 0.1], [-0.2, -0.3]], dtype=np.float32),
            reward=np.array([1.0, -0.5], dtype=np.float32),
            next_obs=next_obs,
            terminated=term,
            episode_done=ep_done,
            stage=stg,
            source_id=1,
            in_fov=np.array([1, 0], dtype=np.uint8),
            target_dist=np.array([0.85, 2.4], dtype=np.float16),
            min_lidar=np.array([1.2, 0.5], dtype=np.float16),
        )
        # Normal continuation keeps obs[t+1] == next_obs[t]; resets generate fresh obs
        obs = next_obs.copy()
        for e in range(2):
            if ep_done[e] > 0.5:
                obs[e] = rng.uniform(0.0, 1.0, size=(490,)).astype(np.float32)

    shard_dir = buf.save_sharded(tmp_path / "sharded_ds", shard_size=40, obs_dtype=np.float16)
    assert (shard_dir / "manifest.json").exists()
    with open(shard_dir / "manifest.json", "r", encoding="utf-8") as f:
        manifest = json.load(f)
    assert manifest["total_transitions"] == 100
    assert len(manifest["shards"]) >= 2

    reloaded = SequenceReplayBuffer.load(shard_dir, device="cpu")
    assert len(reloaded) == len(buf)
    assert reloaded.obs.dtype == np.float16
    assert np.array_equal(reloaded.obs[:50], buf.obs[:50])
    assert np.array_equal(reloaded.next_obs[:50], buf.next_obs[:50])
    assert np.array_equal(reloaded.stages[:50], buf.stages[:50])

    # Verify long-horizon H=20 sampling + boundary masking + float32 upcasting
    batch = reloaded.sample_sequences(batch_size=16, horizon=20, rng=rng, stage_balanced=True)
    assert batch["obs"].dtype == torch.float32
    assert batch["obs"].shape == (20, 16, 490)
    dones_np = batch["episode_dones"].numpy()
    mask_np = batch["valid_mask"].numpy()
    for b in range(16):
        done_idx = np.flatnonzero(dones_np[:-1, b] > 0.5)
        if len(done_idx) > 0:
            first_done = int(done_idx[0])
            assert np.all(mask_np[first_done + 1 :, b] == 0.0)

    # Verify MixedReplaySampler offline-only fallback and 50/50 mixing
    online = SequenceReplayBuffer(capacity=80, obs_dim=490, act_dim=2, num_envs=2, device="cpu")
    mixed = MixedReplaySampler(reloaded, online, offline_ratio=0.5, stage_balanced_offline=True)
    assert mixed.can_sample(horizon=20)
    b_only_off = mixed.sample_sequences(batch_size=10, horizon=20, rng=rng)
    assert b_only_off["obs"].shape == (20, 10, 490)

    for _ in range(25):
        online.add(
            obs=np.zeros((2, 490), dtype=np.float32),
            action=np.zeros((2, 2), dtype=np.float32),
            reward=np.zeros(2, dtype=np.float32),
            next_obs=np.zeros((2, 490), dtype=np.float32),
            terminated=np.zeros(2, dtype=np.float32),
            episode_done=np.zeros(2, dtype=np.float32),
            stage=2,
        )
    b_mixed = mixed.sample_sequences(batch_size=10, horizon=20, rng=rng)
    assert b_mixed["obs"].shape == (20, 10, 490)


def test_hjepa_world_model_and_hierarchical_mppi():
    device = _test_device()
    wm = HJEPAWorldModel(
        obs_dim=490,
        act_dim=2,
        latent_dim_lo=64,
        latent_dim_hi=64,
        macro_stride=5,
        macro_act_dim=16,
        predictor_hidden=128,
    ).to(device)

    h_total, bsz = 20, 8
    obs_seq = torch.rand((h_total, bsz, 490), device=device)
    next_obs_seq = torch.rand((h_total, bsz, 490), device=device)
    act_norm = torch.rand((h_total, bsz, 2), device=device) * 2.0 - 1.0
    valid_mask = torch.ones((h_total, bsz), device=device)
    # Simulate an episode ending mid-chunk at step 7 for batch element 0
    ep_dones = torch.zeros((h_total, bsz), device=device)
    ep_dones[7, 0] = 1.0
    valid_mask[8:, 0] = 0.0

    loss, info = wm.compute_hjepa_loss(obs_seq, next_obs_seq, act_norm, valid_mask, episode_dones=ep_dones)
    assert torch.isfinite(loss)
    assert info["pred_lo"].shape == (5, bsz, 64)
    assert info["pred_hi"].shape == (4, bsz, 64)
    assert info["u_seq"].shape == (4, bsz, 16)
    # Chunk 1 (steps 5..9) started validly (mask=1) but ended after done (jepa_mask=0)
    assert float(info["macro_chunk_mask"][1, 0].item()) == 1.0
    assert float(info["macro_jepa_mask"][1, 0].item()) == 0.0

    loss.backward()
    # Verify H-JEPA belief_gru_lo weight_hh and prev_action weights receive non-zero gradients
    g_hh = wm.belief_gru_lo.weight_hh_l0.grad
    g_ih = wm.belief_gru_lo.weight_ih_l0.grad
    assert g_hh is not None and float(g_hh.abs().max().item()) > 0.0
    assert g_ih is not None and float(g_ih[:, 64:].abs().max().item()) > 0.0
    wm.update_ema()

    # Check MacroActionEncoder constant tiling matches manual repeat
    a_bar = torch.rand((3, 2), device=device) * 2.0 - 1.0
    u_const = wm.macro_action_encoder.encode_constant(a_bar)
    u_rep = wm.macro_action_encoder(a_bar.unsqueeze(1).repeat(1, 5, 1))
    assert torch.allclose(u_const, u_rep, atol=1e-5)

    # Test HierarchicalMPPIPlanner
    planner = HierarchicalMPPIPlanner(
        act_dim=2,
        micro_horizon=5,
        macro_tail_steps=3,
        macro_stride=5,
        num_samples=32,
        num_elites=8,
        num_iterations=2,
        num_pi_trajs=4,
    )
    z_lo_0 = torch.randn((2, 64), device=device)
    z_hi_0 = torch.randn((2, 64), device=device)
    act = planner.plan(
        z_lo_0=z_lo_0,
        z_hi_0=z_hi_0,
        predict_lo_fn=wm.predict_next_lo,
        predict_hi_fn=wm.predict_next_hi,
        macro_act_chunk_fn=wm.macro_action_encoder,
        macro_act_const_fn=wm.macro_action_encoder.encode_constant,
        reward_lo_fn=lambda z, a: -z.pow(2).mean(dim=-1) - a.pow(2).mean(dim=-1),
        reward_hi_fn=lambda z, u: -z.pow(2).mean(dim=-1) - u.pow(2).mean(dim=-1),
        value_hi_fn=lambda z, u: -z.pow(2).mean(dim=-1),
        policy_lo_fn=lambda zl, zh: torch.zeros((zl.shape[0], 2), device=device),
        policy_hi_fn=lambda zh: torch.zeros((zh.shape[0], 2), device=device),
    )
    assert act.shape == (2, 2)
    assert (act >= -1.0001).all() and (act <= 1.0001).all()
    planner.reset_mask([True, False])


def test_hjepa_tdmpc2_agent_lifecycle_and_eval(tmp_path):
    device = _test_device()
    cfg = get_robot_config()

    combined = load_combined_config("hjepa_tdmpc2", None, "configs/curriculum.yaml")
    assert combined["algo"] == "hjepa_tdmpc2"

    algo_cfg = {
        "latent_dim_lo": 64,
        "latent_dim_hi": 64,
        "macro_stride": 5,
        "macro_horizon": 4,
        "horizon": 20,
        "macro_act_dim": 16,
        "predictor_hidden": 128,
        "batch_size": 8,
        "grad_steps_per_iter": 2,
        "wm_pretrain_steps": 2,  # 1st update = WM-only, 2nd update = full RL
        "bc_coef": 0.50,
        "cql_coef": 0.05,
        "entropy_coef": 0.01,
        "planner_macro_steps": 2,
        "planner_samples": 24,
        "planner_elites": 6,
        "planner_iterations": 2,
        "rollout_planner_samples": 16,
        "rollout_planner_elites": 4,
        "rollout_planner_iterations": 1,
        "num_pi_trajs": 4,
    }
    agent = build_agent("hjepa_tdmpc2", obs_dim=490, act_dim=2, algo_cfg=algo_cfg, robot_cfg=cfg).to(device)
    opt = torch.optim.Adam([p for p in agent.parameters() if p.requires_grad], lr=3e-4)

    replay = SequenceReplayBuffer(capacity=160, obs_dim=490, act_dim=2, num_envs=2, device=device)
    for t in range(30):
        replay.add(
            obs=np.random.rand(2, 490).astype(np.float32),
            action=np.array([[0.3, 0.1], [-0.1, -0.2]], dtype=np.float32),
            reward=np.array([0.8, -0.4], dtype=np.float32),
            next_obs=np.random.rand(2, 490).astype(np.float32),
            terminated=np.array([t == 15, False], dtype=np.float32),
            episode_done=np.array([t == 15, False], dtype=np.float32),
            stage=1 if t < 15 else 3,
        )

    # First call runs 2 WM-only warmup steps; second call runs 2 full H-JEPA + TD-MPC2 steps
    m1 = agent.update_from_replay(replay, opt, algo_cfg)
    assert int(agent.grad_step_count.item()) == 2
    assert all(np.isfinite(v) for v in m1.values())

    m2 = agent.update_from_replay(replay, opt, algo_cfg)
    assert int(agent.grad_step_count.item()) == 4
    assert all(np.isfinite(v) for v in m2.values())
    assert "jepa_pred_lo" in m2 and "jepa_pred_hi" in m2
    assert "bc_loss" in m2 and "cql_loss" in m2
    assert float(agent.q_scale_lo.item()) >= 1.0 and float(agent.q_scale_hi.item()) >= 1.0

    # Verify compute_loss(batch)[0].backward() with cql_coef > 0 does not fail on in-place q_scale updates
    full_batch = replay.sample_sequences(batch_size=8, horizon=20)
    opt.zero_grad()
    full_loss, _ = agent.compute_loss(full_batch, rl_enabled=True)
    full_loss.backward()
    assert float(agent.wm.belief_gru_lo.weight_hh_l0.grad.abs().max().item()) > 0.0

    state = agent.init_state(2, device=device)
    dummy_obs = torch.rand((2, 490), device=device)
    # Test both deterministic (eval MPPI budget) and stochastic (rollout MPPI budget)
    phys_act, next_state = agent.act(dummy_obs, state=state, deterministic=True)
    phys_act_roll, _ = agent.act(dummy_obs, state=state, deterministic=False)
    # Test policy-prior-only ablation mode
    agent.use_planner = False
    phys_act_pi, _ = agent.act(dummy_obs, state=state, deterministic=True)
    agent.use_planner = True
    for a_check in (phys_act, phys_act_roll, phys_act_pi):
        assert a_check.shape == (2, 2)
        assert (a_check[:, 0] >= -0.401).all() and (a_check[:, 0] <= 0.801).all()
        assert (a_check[:, 1] >= -0.555).all() and (a_check[:, 1] <= 0.555).all()
    _ = agent.reset_state_mask(next_state, np.array([True, False]))

    ckpt_path = save_checkpoint(
        tmp_path / "hjepa_tdmpc2.pt",
        agent,
        step=100,
        unlocked_stage=3,
        config={"algorithm": algo_cfg},
    )
    reloaded, meta = load_agent(ckpt_path, device=device)
    assert meta["algo"] == "hjepa_tdmpc2"
    assert reloaded._session_grad_steps == 0  # Per-session wm_pretrain_steps resets on reload/warm-start
    reloaded.load_world_model_weights(str(ckpt_path))

    env = gym.make("AckermannFollow-v0")
    try:
        res = evaluate_agent(reloaded, env, n_episodes_per_stage=1, stages=(1,), device=device)
        assert np.isfinite(res["mean_reward"])
    finally:
        env.close()


def test_collect_dataset_and_offline_to_online_runner(tmp_path, monkeypatch):
    # Save a lightweight temp gru_ppo agent so this test has no external checkpoint dependency
    cfg = get_robot_config()
    temp_agent = build_agent("gru_ppo", obs_dim=490, act_dim=2, algo_cfg={"gru_hidden_dim": 64}, robot_cfg=cfg)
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
                "name": "exploratory",
                "kind": "smooth_exploratory",
                "weight": 0.5,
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
    assert set(report["per_stage"].keys()) == {"1", "3", "5"}
    # Exact stage balance across requested stages
    stage_counts = [report["per_stage"][s]["transitions"] for s in ("1", "3", "5")]
    assert len(set(stage_counts)) == 1

    # Run offline + offline-to-online smoke training inside tmp_path so repo outputs stay clean
    monkeypatch.chdir(tmp_path)
    mini_train_cfg = {
        "algo": "hjepa_tdmpc2",
        "algorithm": {
            "total_timesteps": 64,
            "num_envs": 2,
            "n_steps": 32,
            "buffer_capacity": 200,
            "warmup_steps": 0,
            "batch_size": 4,
            "macro_stride": 5,
            "macro_horizon": 2,
            "horizon": 10,
            "grad_steps_per_iter": 1,
            "wm_pretrain_steps": 0,
            "stage_balanced": True,
            "offline_ratio": 0.5,
            "latent_dim_lo": 32,
            "latent_dim_hi": 32,
            "macro_act_dim": 16,
            "predictor_hidden": 64,
            "planner_macro_steps": 1,
            "planner_samples": 16,
            "planner_elites": 4,
            "planner_iterations": 1,
            "num_pi_trajs": 4,
            "learning_rate": 3e-4,
            "gamma": 0.99,
        },
        "curriculum": {"enabled": False},
        "evaluation": {"eval_freq": 64, "n_eval_episodes": 1, "save_best_only": False},
        "runtime": {"vec_env": "sync", "torch_threads": 1},
        "device": "cpu",
    }

    off_run = run_training(
        algo_name="hjepa_tdmpc2",
        cfg=mini_train_cfg,
        exp_name="test_off",
        seed=7,
        curriculum_flag=False,
        start_stage=1,
        dataset_path=str(saved_dir),
    )
    assert (off_run / "checkpoints" / "latest_model.pt").exists()

    o2o_run = run_training(
        algo_name="hjepa_tdmpc2",
        cfg=mini_train_cfg,
        exp_name="test_o2o",
        seed=7,
        curriculum_flag=False,
        start_stage=1,
        preload_dataset_path=str(saved_dir),
        offline_ratio=0.5,
        offline_grad_steps=1,
        total_steps_override=128,
        num_envs_override=2,
    )
    assert (o2o_run / "checkpoints" / "latest_model.pt").exists()
    import yaml

    persisted = yaml.safe_load((o2o_run / "config.yaml").read_text(encoding="utf-8"))
    assert persisted["config"]["algorithm"]["total_timesteps"] == 128
    assert persisted["config"]["seed"] == 7


def test_hjepa_gru_ppo_lifecycle_bptt_and_eval(tmp_path):
    device = _test_device()
    cfg = get_robot_config()

    combined = load_combined_config("hjepa_gru_ppo", None, "configs/curriculum.yaml")
    assert combined["algo"] == "hjepa_gru_ppo"
    assert combined["algorithm"]["total_timesteps"] == 2400000

    algo_cfg = {
        "gru_hidden_dim": 32,
        "latent_dim_lo": 32,
        "latent_dim_hi": 32,
        "macro_stride": 5,
        "macro_horizon": 2,
        "macro_act_dim": 16,
        "predictor_hidden": 64,
        "seq_len": 16,
        "n_epochs": 2,
        "num_mini_batches": 2,
        "jepa_aux_coef": 0.25,
        "ema_tau": 0.95,
        "sigreg_coef": 0.25,
        "learning_rate": 3e-4,
    }
    agent = build_agent("hjepa_gru_ppo", obs_dim=490, act_dim=2, algo_cfg=algo_cfg, robot_cfg=cfg).to(device)
    assert agent.training_mode == "on_policy"
    assert agent.wm.use_recurrent_belief is False
    opt = torch.optim.Adam([p for p in agent.parameters() if p.requires_grad], lr=3e-4)

    state = agent.init_state(2, device=device)
    dummy_obs = torch.rand((2, 490), dtype=torch.float32, device=device)
    phys_act, next_state = agent.act(dummy_obs, state=state, deterministic=True)
    assert phys_act.shape == (2, 2)
    assert (phys_act[:, 0] >= -0.401).all() and (phys_act[:, 0] <= 0.801).all()
    assert (phys_act[:, 1] >= -0.555).all() and (phys_act[:, 1] <= 0.555).all()
    _ = agent.reset_state_mask(next_state, np.array([True, False]))

    rb = RolloutBuffer(buffer_size=32, obs_dim=490, act_dim=2, device=device, num_envs=2, gru_hidden_dim=32)
    hx = agent.init_state(2, device=device)
    for t in range(32):
        step_obs = torch.rand((2, 490), dtype=torch.float32, device=device)
        act_t, logp_t, _, val_t, hx, raw_t = agent.get_action_and_value(
            step_obs, hx=hx, return_hidden=True, return_raw_action=True
        )
        # Inject mid-chunk episode resets to verify episode-boundary JEPA masking
        ep_done = np.array([t in (7, 19), t in (11, 27)], dtype=np.float32)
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
        )
        hx = agent.reset_state_mask(hx, ep_done > 0.5)

    last_val = agent.get_value(dummy_obs, hx=hx).squeeze(-1).detach().cpu().numpy()
    rb.compute_returns_and_advantages(last_val)

    ema_before = next(agent.wm.target_backbone.parameters()).detach().clone()
    metrics = agent.update_on_policy(rb, opt, algo_cfg)
    ema_after = next(agent.wm.target_backbone.parameters()).detach()

    expected_keys = {
        "loss_pi",
        "loss_v",
        "entropy",
        "jepa_aux",
        "jepa_pred_lo",
        "jepa_pred_hi",
        "sigreg_lo",
        "sigreg_hi",
        "z_lo_std",
        "z_hi_std",
    }
    assert expected_keys.issubset(metrics.keys())
    assert all(np.isfinite(v) for v in metrics.values())
    assert not torch.allclose(ema_before, ema_after)

    # Also verify boundary-masked JEPA update in flat lewm_rl_modelfree PPO arm
    flat_cfg = {
        "policy_type": "ppo",
        "latent_dim": 32,
        "gru_hidden_dim": 32,
        "seq_len": 16,
        "n_epochs": 1,
        "num_mini_batches": 2,
        "jepa_aux_coef": 0.25,
    }
    flat_agent = build_agent("lewm_rl_modelfree", obs_dim=490, act_dim=2, algo_cfg=flat_cfg, robot_cfg=cfg).to(device)
    flat_opt = torch.optim.Adam([p for p in flat_agent.parameters() if p.requires_grad], lr=3e-4)
    flat_metrics = flat_agent.update_on_policy(rb, flat_opt, flat_cfg)
    assert all(np.isfinite(v) for v in flat_metrics.values())

    ckpt_path = save_checkpoint(
        tmp_path / "hjepa_gru_ppo.pt",
        agent,
        step=256,
        unlocked_stage=2,
        config={"algorithm": algo_cfg},
    )
    reloaded, meta = load_agent(ckpt_path, device=device)
    assert meta["algo"] == "hjepa_gru_ppo"
    reloaded.load_world_model_weights(str(ckpt_path))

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
            assert np.isfinite(res["stage_breakdown"][1]["mean_dist_err"])
    finally:
        env.close()


def test_compare_runs_csv_and_markdown(tmp_path):
    run_dir = tmp_path / "exp_mock_hjepa"
    (run_dir / "logs").mkdir(parents=True)
    (run_dir / "config.yaml").write_text("algo: hjepa_gru_ppo\n", encoding="utf-8")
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
    assert results[0]["algo"] == "hjepa_gru_ppo"
    md = format_markdown_tables(results, eval_modes=())
    assert "Curriculum Sample Efficiency" in md
    assert "hjepa_gru_ppo" in md
    assert "147k" in md
