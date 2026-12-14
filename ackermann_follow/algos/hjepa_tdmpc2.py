"""
H-JEPA + TD-MPC2 (`hjepa_tdmpc2`):
Combines a 2-level Hierarchical JEPA world model (micro dt=0.05s + macro dT=K*0.05s)
with multi-timescale TD-MPC2 learning, offline conservatism (running Q-scale normalization,
Advantage-Weighted TD3+BC anchoring, CQL-lite OOD Q penalty), and dual-budget Hierarchical MPPI:
  - Level 1 (Micro): RewardHead_lo, TerminationHead_lo, Two-Hot TwinQ_lo (+ EMA), PolicyPrior_lo
  - Level 2 (Macro): K-step chunk RewardHead_hi, TerminationHead_hi, Two-Hot TwinQ_hi (+ EMA), PolicyPrior_hi
  - Test-time HierarchicalMPPIPlanner: K micro hops + H_macro_tail macro hops (~1.0 s lookahead in 8 hops)
"""

from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ackermann_follow.algos.base import BaseAgent
from ackermann_follow.config import RobotConfig
from ackermann_follow.models.heads import (
    RewardHead,
    TanhGaussianActor,
    TerminationHead,
    TwinQNet,
    two_hot_encode,
)
from ackermann_follow.models.world_models.hjepa import HJEPAWorldModel
from ackermann_follow.planners.mppi import HierarchicalMPPIPlanner


class HJEPATDMPC2Agent(BaseAgent):
    """Joint Hierarchical JEPA World Model + Two-Timescale TD-MPC2 and Hierarchical MPPI."""

    algo_name = "hjepa_tdmpc2"
    training_mode = "off_policy"

    def __init__(
        self,
        obs_dim: int | None = None,
        act_dim: int = 2,
        latent_dim_lo: int = 128,
        latent_dim_hi: int = 128,
        macro_stride: int = 5,
        macro_act_dim: int = 32,
        predictor_hidden: int = 256,
        ema_tau: float = 0.99,
        q_ema_tau: float = 0.01,
        sigreg_coef: float = 0.25,
        pred_decay_lo: float = 0.90,
        pred_decay_hi: float = 0.90,
        macro_loss_weight: float = 1.0,
        use_recurrent_belief: bool = True,
        num_bins: int = 101,
        vmin: float = -10.0,
        vmax: float = 10.0,
        gamma: float = 0.99,
        jepa_coef: float = 2.0,
        reward_coef: float = 1.0,
        done_coef: float = 0.5,
        value_coef: float = 0.5,
        entropy_coef: float = 0.01,
        bc_coef: float = 0.50,
        awr_beta: float = 1.0,
        cql_coef: float = 0.05,
        macro_horizon: int = 4,
        planner_macro_steps: int = 3,
        planner_samples: int = 128,
        planner_elites: int = 24,
        planner_iterations: int = 3,
        rollout_planner_samples: int = 64,
        rollout_planner_elites: int = 16,
        rollout_planner_iterations: int = 2,
        num_pi_trajs: int = 16,
        temperature: float = 0.5,
        wm_pretrain_steps: int = 0,
        use_planner: bool = True,
        robot_cfg: RobotConfig | None = None,
    ) -> None:
        super().__init__(robot_cfg=robot_cfg)
        cfg = self.robot_cfg
        self.obs_dim = int(obs_dim if obs_dim is not None else cfg.obs_dim)
        self.act_dim = int(act_dim)
        self.latent_dim_lo = int(latent_dim_lo)
        self.latent_dim_hi = int(latent_dim_hi)
        self.macro_stride = int(macro_stride)
        self.macro_act_dim = int(macro_act_dim)
        self.q_ema_tau = float(q_ema_tau)
        self.num_bins = int(num_bins)
        self.vmin = float(vmin)
        self.vmax = float(vmax)
        self.gamma = float(gamma)
        self.jepa_coef = float(jepa_coef)
        self.reward_coef = float(reward_coef)
        self.done_coef = float(done_coef)
        self.value_coef = float(value_coef)
        self.entropy_coef = float(entropy_coef)
        self.bc_coef = float(bc_coef)
        self.awr_beta = float(awr_beta)
        self.cql_coef = float(cql_coef)
        self.macro_horizon = int(macro_horizon)
        self.horizon = self.macro_stride * self.macro_horizon
        self.wm_pretrain_steps = int(wm_pretrain_steps)
        self.use_planner = bool(use_planner)
        self.rollout_planner_samples = int(rollout_planner_samples)
        self.rollout_planner_elites = int(rollout_planner_elites)
        self.rollout_planner_iterations = int(rollout_planner_iterations)

        self.register_buffer("grad_step_count", torch.tensor(0, dtype=torch.long))
        self.register_buffer("q_scale_lo", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("q_scale_hi", torch.tensor(1.0, dtype=torch.float32))
        self._session_grad_steps = 0

        self.wm = HJEPAWorldModel(
            obs_dim=self.obs_dim,
            act_dim=self.act_dim,
            latent_dim_lo=self.latent_dim_lo,
            latent_dim_hi=self.latent_dim_hi,
            macro_stride=self.macro_stride,
            macro_act_dim=self.macro_act_dim,
            predictor_hidden=predictor_hidden,
            ema_tau=ema_tau,
            sigreg_coef=sigreg_coef,
            pred_decay_lo=pred_decay_lo,
            pred_decay_hi=pred_decay_hi,
            macro_loss_weight=macro_loss_weight,
            use_recurrent_belief=use_recurrent_belief,
            robot_cfg=cfg,
        )

        # Level 1 (Micro) TD-MPC2 heads
        self.reward_head_lo = RewardHead(
            latent_dim=self.latent_dim_lo,
            act_dim=self.act_dim,
            hidden_dim=256,
            num_bins=self.num_bins,
            vmin=self.vmin,
            vmax=self.vmax,
        )
        self.termination_head_lo = TerminationHead(latent_dim=self.latent_dim_lo, hidden_dim=128)
        self.q_net_lo = TwinQNet(
            latent_dim=self.latent_dim_lo,
            act_dim=self.act_dim,
            hidden_dim=256,
            num_bins=self.num_bins,
            vmin=self.vmin,
            vmax=self.vmax,
        )
        self.target_q_net_lo = copy.deepcopy(self.q_net_lo)
        for p in self.target_q_net_lo.parameters():
            p.requires_grad_(False)
        self.policy_prior_lo = TanhGaussianActor(
            self.latent_dim_lo + self.latent_dim_hi,
            act_dim=self.act_dim,
            hidden_dims=(256, 128),
            state_dependent_std=True,
            robot_cfg=cfg,
        )

        # Level 2 (Macro) TD-MPC2 heads (chunk-discounted reward, termination, value, macro prior)
        self.reward_head_hi = RewardHead(
            latent_dim=self.latent_dim_hi,
            act_dim=self.macro_act_dim,
            hidden_dim=256,
            num_bins=self.num_bins,
            vmin=self.vmin,
            vmax=self.vmax,
        )
        self.termination_head_hi = TerminationHead(latent_dim=self.latent_dim_hi, hidden_dim=128)
        self.q_net_hi = TwinQNet(
            latent_dim=self.latent_dim_hi,
            act_dim=self.macro_act_dim,
            hidden_dim=256,
            num_bins=self.num_bins,
            vmin=self.vmin,
            vmax=self.vmax,
        )
        self.target_q_net_hi = copy.deepcopy(self.q_net_hi)
        for p in self.target_q_net_hi.parameters():
            p.requires_grad_(False)
        self.policy_prior_hi = TanhGaussianActor(
            self.latent_dim_hi,
            act_dim=self.act_dim,
            hidden_dims=(256, 128),
            state_dependent_std=True,
            robot_cfg=cfg,
        )

        self.planner = HierarchicalMPPIPlanner(
            act_dim=self.act_dim,
            micro_horizon=self.macro_stride,
            macro_tail_steps=int(planner_macro_steps),
            macro_stride=self.macro_stride,
            num_samples=planner_samples,
            num_elites=planner_elites,
            num_iterations=planner_iterations,
            num_pi_trajs=num_pi_trajs,
            temperature=temperature,
            gamma=self.gamma,
        )

        self._init_kwargs = {
            "obs_dim": self.obs_dim,
            "act_dim": self.act_dim,
            "latent_dim_lo": self.latent_dim_lo,
            "latent_dim_hi": self.latent_dim_hi,
            "macro_stride": self.macro_stride,
            "macro_act_dim": self.macro_act_dim,
            "predictor_hidden": int(predictor_hidden),
            "ema_tau": float(ema_tau),
            "q_ema_tau": self.q_ema_tau,
            "sigreg_coef": float(sigreg_coef),
            "pred_decay_lo": float(pred_decay_lo),
            "pred_decay_hi": float(pred_decay_hi),
            "macro_loss_weight": float(macro_loss_weight),
            "use_recurrent_belief": bool(use_recurrent_belief),
            "num_bins": self.num_bins,
            "vmin": self.vmin,
            "vmax": self.vmax,
            "gamma": self.gamma,
            "jepa_coef": self.jepa_coef,
            "reward_coef": self.reward_coef,
            "done_coef": self.done_coef,
            "value_coef": self.value_coef,
            "entropy_coef": self.entropy_coef,
            "bc_coef": self.bc_coef,
            "awr_beta": self.awr_beta,
            "cql_coef": self.cql_coef,
            "macro_horizon": self.macro_horizon,
            "planner_macro_steps": int(planner_macro_steps),
            "planner_samples": int(planner_samples),
            "planner_elites": int(planner_elites),
            "planner_iterations": int(planner_iterations),
            "rollout_planner_samples": self.rollout_planner_samples,
            "rollout_planner_elites": self.rollout_planner_elites,
            "rollout_planner_iterations": self.rollout_planner_iterations,
            "num_pi_trajs": int(num_pi_trajs),
            "temperature": float(temperature),
            "wm_pretrain_steps": self.wm_pretrain_steps,
            "use_planner": self.use_planner,
        }

    def export_metadata(self) -> dict[str, Any]:
        return dict(self._init_kwargs)

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        """Backfill newer running-scale buffers when loading earlier `hjepa_tdmpc2` checkpoints."""
        patched = dict(state_dict)
        if "q_scale_lo" not in patched:
            patched["q_scale_lo"] = self.q_scale_lo.detach().clone()
        if "q_scale_hi" not in patched:
            patched["q_scale_hi"] = self.q_scale_hi.detach().clone()
        return super().load_state_dict(patched, strict=strict, assign=assign)

    def load_world_model_weights(self, wm_ckpt_path: str) -> None:
        """Initialize `self.wm` from a pretrained H-JEPA (or compatible) checkpoint."""
        ckpt = torch.load(wm_ckpt_path, map_location=self.v_min.device, weights_only=False)
        sd = (
            ckpt["model_state_dict"]
            if isinstance(ckpt, dict) and "model_state_dict" in ckpt
            else ckpt
        )
        wm_sd = {k[len("wm.") :]: v for k, v in sd.items() if k.startswith("wm.")}
        if wm_sd:
            self.wm.load_state_dict(wm_sd, strict=False)

    def init_state(
        self, batch_size: int = 1, device: torch.device | None = None
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        if device is None:
            device = self.v_min.device
        belief = self.wm.init_belief(batch_size, device)
        prev_act = torch.zeros((batch_size, self.act_dim), dtype=torch.float32, device=device)
        self.planner.reset()
        return (belief, prev_act)

    def reset_state_mask(
        self,
        state: tuple[torch.Tensor | None, torch.Tensor] | None,
        done_mask: np.ndarray | torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor] | None:
        self.planner.reset_mask(done_mask)
        return super().reset_state_mask(state, done_mask)

    @torch.no_grad()
    def act(
        self,
        obs: torch.Tensor,
        state: tuple[torch.Tensor | None, torch.Tensor] | None = None,
        deterministic: bool = True,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor | None, torch.Tensor]]:
        bsz = obs.shape[0]
        if state is None:
            belief, prev_act = self.init_state(bsz, obs.device)
        else:
            belief, prev_act = state

        z_lo, z_hi, next_belief = self.wm.step_belief(obs, prev_action_norm=prev_act, belief=belief)
        if not self.use_planner:
            z_cat = torch.cat([z_lo, z_hi], dim=-1)
            if deterministic:
                norm_act = self.policy_prior_lo.deterministic(z_cat, return_physical=False)
            else:
                norm_act, _, _, _ = self.policy_prior_lo.sample(z_cat, return_physical=False)
        else:
            # Lighter MPPI budget during stochastic online rollouts (~3x faster on CPU);
            # full budget during deterministic evaluation and deployment.
            n_samp = None if deterministic else self.rollout_planner_samples
            n_elites = None if deterministic else self.rollout_planner_elites
            n_iters = None if deterministic else self.rollout_planner_iterations
            norm_act = self.planner.plan(
                z_lo_0=z_lo,
                z_hi_0=z_hi,
                predict_lo_fn=self.wm.predict_next_lo,
                predict_hi_fn=self.wm.predict_next_hi,
                macro_act_chunk_fn=self.wm.macro_action_encoder,
                macro_act_const_fn=self.wm.macro_action_encoder.encode_constant,
                reward_lo_fn=self.reward_head_lo,
                reward_hi_fn=self.reward_head_hi,
                value_hi_fn=self.q_net_hi.min_q,
                value_lo_fn=self.q_net_lo.min_q,
                policy_lo_fn=lambda zl, zh: self.policy_prior_lo.deterministic(
                    torch.cat([zl, zh], dim=-1), return_physical=False
                ),
                policy_hi_fn=lambda zh: self.policy_prior_hi.deterministic(
                    zh, return_physical=False
                ),
                policy_lo_sample_fn=lambda zl, zh: self.policy_prior_lo.sample(
                    torch.cat([zl, zh], dim=-1), return_physical=False
                )[0],
                policy_hi_sample_fn=lambda zh: self.policy_prior_hi.sample(
                    zh, return_physical=False
                )[0],
                term_lo_fn=self.termination_head_lo,
                term_hi_fn=self.termination_head_hi,
                deterministic=deterministic,
                num_samples_override=n_samp,
                num_elites_override=n_elites,
                num_iterations_override=n_iters,
            )
        phys_act = self.scale_action(norm_act)
        return phys_act, (next_belief, norm_act)

    def _compute_wm_and_q_losses(
        self, batch: dict[str, torch.Tensor], rl_enabled: bool = True
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, float]]:
        obs_seq = batch["obs"]
        next_obs_seq = batch["next_obs"]
        act_norm_seq = self.unscale_action(batch["actions"]).clamp(-1.0, 1.0)
        rewards = batch["rewards"]
        terminateds = batch["terminateds"]
        ep_dones = batch["episode_dones"]
        valid_mask = batch["valid_mask"]

        h_total, bsz, _ = obs_seq.shape
        k = self.macro_stride
        n_macro = h_total // k
        used_len = n_macro * k

        # 1. Two-level H-JEPA prediction + dual SIGReg
        jepa_loss, jepa_info = self.wm.compute_hjepa_loss(
            obs_seq=obs_seq,
            next_obs_seq=next_obs_seq,
            actions_norm_seq=act_norm_seq,
            valid_mask=valid_mask,
            episode_dones=ep_dones,
        )

        z_lo_state = jepa_info["z_lo_state_seq"]
        z_hi_state = jepa_info["z_hi_state_seq"]
        pred_lo = jepa_info["pred_lo"]  # [K, B, D_lo]
        pred_lo_warm = jepa_info.get("pred_lo_warm")  # [K, B, D_lo] or None
        pred_hi = jepa_info["pred_hi"]  # [M, B, D_hi]
        u_seq = jepa_info["u_seq"]  # [M, B, D_u]
        macro_jepa_mask = jepa_info["macro_jepa_mask"]  # [M, B]
        macro_chunk_mask = jepa_info["macro_chunk_mask"]  # [M, B]

        z_lo_rollout = torch.cat([z_lo_state[:1], pred_lo[:-1]], dim=0)  # [K, B, D_lo]
        z_hi_rollout = torch.cat([z_hi_state[:1], pred_hi[:-1]], dim=0)  # [M, B, D_hi]

        rew_chunks = rewards[:used_len].reshape(n_macro, k, bsz)
        term_chunks = terminateds[:used_len].reshape(n_macro, k, bsz)
        valid_chunks = valid_mask[:used_len].reshape(n_macro, k, bsz)
        act_chunks_raw = act_norm_seq[:used_len].reshape(n_macro, k, bsz, self.act_dim)
        valid_c_exp = valid_chunks.unsqueeze(-1)
        act_chunks_mean = (act_chunks_raw * valid_c_exp).sum(dim=1) / valid_c_exp.sum(dim=1).clamp_min(1.0)

        lo_step_w = torch.tensor(
            [math.pow(self.wm.pred_decay_lo, t) for t in range(k)],
            dtype=obs_seq.dtype,
            device=obs_seq.device,
        ).unsqueeze(-1)
        lo_weights = valid_mask[:k] * lo_step_w

        hi_step_w = torch.tensor(
            [math.pow(self.wm.pred_decay_hi, m) for m in range(n_macro)],
            dtype=obs_seq.dtype,
            device=obs_seq.device,
        ).unsqueeze(-1)

        gamma_pows = torch.tensor(
            [math.pow(self.gamma, j) for j in range(k)],
            dtype=obs_seq.dtype,
            device=obs_seq.device,
        ).view(1, k, 1)
        chunk_rewards = (rew_chunks * valid_chunks * gamma_pows).sum(dim=1)  # [M, B]
        chunk_terms = (term_chunks * valid_chunks).amax(dim=1).clamp(0.0, 1.0)  # [M, B]
        # Exclude mid-chunk time-limit truncations so partial chunks never train K-step macro heads
        macro_td_mask = torch.maximum(macro_jepa_mask, macro_chunk_mask * chunk_terms)
        hi_td_weights = macro_td_mask * hi_step_w

        # 2. Level 1 (Micro) Two-Hot Reward & Termination Loss
        rew_lo_logits = self.reward_head_lo.forward_logits(z_lo_rollout, act_norm_seq[:k])
        rew_lo_tgt = two_hot_encode(
            rewards[:k], num_bins=self.num_bins, vmin=self.vmin, vmax=self.vmax
        )
        rew_lo_ce = -(rew_lo_tgt * F.log_softmax(rew_lo_logits, dim=-1)).sum(dim=-1)
        rew_lo_loss = (rew_lo_ce * lo_weights).sum() / lo_weights.sum().clamp_min(1.0)

        has_warm_lo = (
            self.wm.use_recurrent_belief
            and pred_lo_warm is not None
            and n_macro >= 2
            and float((valid_mask[k : 2 * k] * lo_step_w).sum().item()) > 0.5
        )
        if has_warm_lo:
            assert pred_lo_warm is not None
            z_lo_warm_roll = torch.cat([z_lo_state[k : k + 1], pred_lo_warm[:-1]], dim=0)
            lo_warm_weights = valid_mask[k : 2 * k] * lo_step_w
            rew_lo_w_logits = self.reward_head_lo.forward_logits(
                z_lo_warm_roll, act_norm_seq[k : 2 * k]
            )
            rew_lo_w_tgt = two_hot_encode(
                rewards[k : 2 * k], num_bins=self.num_bins, vmin=self.vmin, vmax=self.vmax
            )
            rew_lo_w_ce = -(rew_lo_w_tgt * F.log_softmax(rew_lo_w_logits, dim=-1)).sum(dim=-1)
            rew_lo_w_loss = (rew_lo_w_ce * lo_warm_weights).sum() / lo_warm_weights.sum().clamp_min(1.0)
            rew_lo_loss = 0.5 * (rew_lo_loss + rew_lo_w_loss)

        done_lo_logits = self.termination_head_lo.forward_logit(pred_lo)
        done_lo_bce = F.binary_cross_entropy_with_logits(
            done_lo_logits, terminateds[:k], reduction="none"
        )
        done_lo_loss = (done_lo_bce * lo_weights).sum() / lo_weights.sum().clamp_min(1.0)

        # 3. Level 2 (Macro) Chunk-Discounted Reward & Termination Loss
        rew_hi_logits = self.reward_head_hi.forward_logits(z_hi_rollout, u_seq)
        rew_hi_tgt = two_hot_encode(
            chunk_rewards, num_bins=self.num_bins, vmin=self.vmin, vmax=self.vmax
        )
        rew_hi_ce = -(rew_hi_tgt * F.log_softmax(rew_hi_logits, dim=-1)).sum(dim=-1)
        rew_hi_loss = (rew_hi_ce * hi_td_weights).sum() / hi_td_weights.sum().clamp_min(1.0)

        done_hi_logits = self.termination_head_hi.forward_logit(pred_hi)
        done_hi_bce = F.binary_cross_entropy_with_logits(
            done_hi_logits, chunk_terms, reduction="none"
        )
        done_hi_loss = (done_hi_bce * hi_td_weights).sum() / hi_td_weights.sum().clamp_min(1.0)

        rew_loss = rew_lo_loss + rew_hi_loss
        done_loss = done_lo_loss + done_hi_loss

        # 4. Two-Level Two-Hot TD Value Losses + Optional CQL-Lite OOD Q Conservatism
        td_loss = obs_seq.new_zeros(())
        cql_loss = obs_seq.new_zeros(())
        s_lo = float(self.q_scale_lo.item())
        s_hi = float(self.q_scale_hi.item())
        if rl_enabled:
            # Micro TD targets
            with torch.no_grad():
                z_lo_next_tgt = self.wm.encode_target_lo(next_obs_seq[:k])
                z_hi_next_lo_tgt = self.wm.encode_target_hi(next_obs_seq[:k])
                next_lo_act, _, _, _ = self.policy_prior_lo.sample(
                    torch.cat([z_lo_next_tgt, z_hi_next_lo_tgt], dim=-1), return_physical=False
                )
                next_q_lo = self.target_q_net_lo.min_q(z_lo_next_tgt, next_lo_act)
                td_lo_scalar = rewards[:k] + self.gamma * (1.0 - terminateds[:k]) * next_q_lo
                td_lo_two_hot = two_hot_encode(
                    td_lo_scalar, num_bins=self.num_bins, vmin=self.vmin, vmax=self.vmax
                )

            q1_lo_l, q2_lo_l = self.q_net_lo.forward_logits(z_lo_rollout, act_norm_seq[:k])
            q_lo_ce = -(td_lo_two_hot * F.log_softmax(q1_lo_l, dim=-1)).sum(dim=-1) - (
                td_lo_two_hot * F.log_softmax(q2_lo_l, dim=-1)
            ).sum(dim=-1)
            td_lo_loss = (q_lo_ce * lo_weights).sum() / lo_weights.sum().clamp_min(1.0)

            if has_warm_lo:
                with torch.no_grad():
                    z_lo_w_next = self.wm.encode_target_lo(next_obs_seq[k : 2 * k])
                    z_hi_w_next = self.wm.encode_target_hi(next_obs_seq[k : 2 * k])
                    next_lo_w_act, _, _, _ = self.policy_prior_lo.sample(
                        torch.cat([z_lo_w_next, z_hi_w_next], dim=-1), return_physical=False
                    )
                    next_q_lo_w = self.target_q_net_lo.min_q(z_lo_w_next, next_lo_w_act)
                    td_lo_w_scalar = (
                        rewards[k : 2 * k] + self.gamma * (1.0 - terminateds[k : 2 * k]) * next_q_lo_w
                    )
                    td_lo_w_two_hot = two_hot_encode(
                        td_lo_w_scalar, num_bins=self.num_bins, vmin=self.vmin, vmax=self.vmax
                    )
                q1_lo_wl, q2_lo_wl = self.q_net_lo.forward_logits(
                    z_lo_warm_roll, act_norm_seq[k : 2 * k]
                )
                q_lo_w_ce = -(td_lo_w_two_hot * F.log_softmax(q1_lo_wl, dim=-1)).sum(dim=-1) - (
                    td_lo_w_two_hot * F.log_softmax(q2_lo_wl, dim=-1)
                ).sum(dim=-1)
                td_lo_w_loss = (q_lo_w_ce * lo_warm_weights).sum() / lo_warm_weights.sum().clamp_min(1.0)
                td_lo_loss = 0.5 * (td_lo_loss + td_lo_w_loss)

            # Macro TD targets (gamma^K discounting, masking mid-chunk truncations cleanly)
            macro_end_idx = [(m + 1) * k - 1 for m in range(n_macro)]
            with torch.no_grad():
                z_hi_next_tgt = self.wm.encode_target_hi(next_obs_seq[macro_end_idx])
                next_hi_act, _, _, _ = self.policy_prior_hi.sample(
                    z_hi_next_tgt, return_physical=False
                )
                next_u_hi = self.wm.macro_action_encoder.encode_constant(next_hi_act)
                next_q_hi = self.target_q_net_hi.min_q(z_hi_next_tgt, next_u_hi)
                td_hi_scalar = (
                    chunk_rewards + (self.gamma ** k) * (1.0 - chunk_terms) * next_q_hi
                )
                td_hi_two_hot = two_hot_encode(
                    td_hi_scalar, num_bins=self.num_bins, vmin=self.vmin, vmax=self.vmax
                )

            q1_hi_l, q2_hi_l = self.q_net_hi.forward_logits(z_hi_rollout, u_seq)
            q_hi_ce = -(td_hi_two_hot * F.log_softmax(q1_hi_l, dim=-1)).sum(dim=-1) - (
                td_hi_two_hot * F.log_softmax(q2_hi_l, dim=-1)
            ).sum(dim=-1)
            td_hi_loss = (q_hi_ce * hi_td_weights).sum() / hi_td_weights.sum().clamp_min(1.0)
            td_loss = td_lo_loss + td_hi_loss

            # CQL-lite OOD conservatism: penalize only when random OOD Q exceeds in-dataset Q
            if self.cql_coef > 0.0:
                z_lo_det = z_lo_rollout.detach()
                a_ood_lo = torch.empty_like(act_norm_seq[:k]).uniform_(-1.0, 1.0)
                q1_ood_lo, q2_ood_lo = self.q_net_lo.forward(z_lo_det, a_ood_lo)
                with torch.no_grad():
                    q_data_lo_det = self.q_net_lo.min_q(z_lo_det, act_norm_seq[:k])
                cql_lo_t = (
                    F.relu(q1_ood_lo - q_data_lo_det) + F.relu(q2_ood_lo - q_data_lo_det)
                ) / s_lo
                cql_lo_loss = (cql_lo_t * lo_weights).sum() / lo_weights.sum().clamp_min(1.0)

                z_hi_det = z_hi_rollout.detach()
                a_ood_hi = torch.empty(
                    (n_macro, bsz, self.act_dim), dtype=obs_seq.dtype, device=obs_seq.device
                ).uniform_(-1.0, 1.0)
                with torch.no_grad():
                    u_ood_hi = self.wm.macro_action_encoder.encode_constant(a_ood_hi)
                    q_data_hi_det = self.q_net_hi.min_q(z_hi_det, u_seq.detach())
                q1_ood_hi, q2_ood_hi = self.q_net_hi.forward(z_hi_det, u_ood_hi)
                cql_hi_t = (
                    F.relu(q1_ood_hi - q_data_hi_det) + F.relu(q2_ood_hi - q_data_hi_det)
                ) / s_hi
                cql_hi_loss = (cql_hi_t * hi_td_weights).sum() / hi_td_weights.sum().clamp_min(1.0)
                cql_loss = cql_lo_loss + cql_hi_loss

        wm_q_loss = (
            self.jepa_coef * jepa_loss
            + self.reward_coef * rew_loss
            + self.done_coef * done_loss
            + self.value_coef * td_loss
            + self.cql_coef * cql_loss
        )
        z_lo_pi_in = z_lo_rollout.detach()
        z_hi_ctx_lo_in = z_hi_state[0].detach().unsqueeze(0).expand(k, bsz, self.latent_dim_hi)
        lo_w_pi = lo_weights
        act_lo_pi = act_norm_seq[:k].detach()
        term_lo_pi = terminateds[:k].detach()
        if has_warm_lo:
            z_lo_pi_in = torch.cat([z_lo_pi_in, z_lo_warm_roll.detach()], dim=0)
            z_hi_ctx_lo_in = torch.cat(
                [z_hi_ctx_lo_in, z_hi_state[k].detach().unsqueeze(0).expand(k, bsz, self.latent_dim_hi)],
                dim=0,
            )
            lo_w_pi = torch.cat([lo_w_pi, lo_warm_weights], dim=0)
            act_lo_pi = torch.cat([act_lo_pi, act_norm_seq[k : 2 * k].detach()], dim=0)
            term_lo_pi = torch.cat([term_lo_pi, terminateds[k : 2 * k].detach()], dim=0)

        ctx = {
            "z_lo_rollout": z_lo_pi_in,
            "z_hi_ctx_lo": z_hi_ctx_lo_in,
            "z_hi_rollout": z_hi_rollout.detach(),
            "lo_weights": lo_w_pi,
            "hi_weights": hi_td_weights,
            "act_norm_lo": act_lo_pi,
            "act_norm_hi_mean": act_chunks_mean.detach(),
            "u_seq": u_seq.detach(),
            "term_lo": term_lo_pi,
            "term_hi": chunk_terms.detach(),
        }
        metrics = {
            "loss_v": float(td_loss.item() if rl_enabled else rew_loss.item()),
            "jepa_pred_lo": float(jepa_info["jepa_pred_lo"].item()),
            "jepa_pred_hi": float(jepa_info["jepa_pred_hi"].item()),
            "sigreg_lo": float(jepa_info["sigreg_lo"].item()),
            "sigreg_hi": float(jepa_info["sigreg_hi"].item()),
            "rew_loss": float(rew_loss.item()),
            "done_loss": float(done_loss.item()),
            "cql_loss": float(cql_loss.item()),
            "z_lo_std": float(jepa_info["z_lo_std"].item()),
            "z_hi_std": float(jepa_info["z_hi_std"].item()),
        }
        return wm_q_loss, ctx, metrics

    def _compute_policy_loss(
        self, ctx: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, float, float]:
        z_lo_pi = ctx["z_lo_rollout"]
        z_hi_ctx = ctx["z_hi_ctx_lo"]
        z_hi_pi = ctx["z_hi_rollout"]
        lo_w = ctx["lo_weights"]
        hi_w = ctx["hi_weights"]
        act_norm_lo = ctx["act_norm_lo"]
        act_norm_hi_mean = ctx["act_norm_hi_mean"]
        u_seq_data = ctx["u_seq"]
        term_lo = ctx["term_lo"]
        term_hi = ctx["term_hi"]

        lo_w_sum = lo_w.sum().clamp_min(1.0)
        hi_w_sum = hi_w.sum().clamp_min(1.0)

        # Micro policy prior: scale-normalized Q + entropy + Advantage-Weighted TD3+BC anchoring
        s_lo = float(self.q_scale_lo.item())
        z_lo_cat = torch.cat([z_lo_pi, z_hi_ctx], dim=-1)
        pi_lo_act, _, pi_lo_ent, _ = self.policy_prior_lo.sample(z_lo_cat, return_physical=False)
        q_lo_pi = self.q_net_lo.min_q(z_lo_pi, pi_lo_act)

        pi_lo_rl = (-(q_lo_pi / s_lo + self.entropy_coef * pi_lo_ent) * lo_w).sum() / lo_w_sum
        bc_lo_loss = z_lo_pi.new_zeros(())
        if self.bc_coef > 0.0:
            pi_lo_mean = self.policy_prior_lo.deterministic(z_lo_cat, return_physical=False)
            with torch.no_grad():
                q_lo_data = self.q_net_lo.min_q(z_lo_pi, act_norm_lo)
                adv_lo = (q_lo_data - q_lo_pi.detach()) / s_lo
                w_bc_lo = (
                    torch.exp(torch.clamp(self.awr_beta * adv_lo, -3.0, 1.5)).clamp(0.05, 2.5)
                    * (1.0 - term_lo)
                )
            bc_lo_loss = (
                (pi_lo_mean - act_norm_lo).pow(2).mean(dim=-1) * w_bc_lo * lo_w
            ).sum() / lo_w_sum
        pi_lo_loss = pi_lo_rl + self.bc_coef * bc_lo_loss

        with torch.no_grad():
            scale_lo_batch = torch.maximum(
                q_lo_pi.abs().mean(), q_lo_pi.std(unbiased=False) * 2.0
            ).clamp_min(1.0)
            self.q_scale_lo.mul_(0.99).add_(scale_lo_batch, alpha=0.01)

        # Macro policy prior: scale-normalized Q_hi + entropy + AWR-TD3+BC on chunk mean actions
        s_hi = float(self.q_scale_hi.item())
        pi_hi_act, _, pi_hi_ent, _ = self.policy_prior_hi.sample(z_hi_pi, return_physical=False)
        u_hi_pi = self.wm.macro_action_encoder.encode_constant(pi_hi_act)
        q_hi_pi = self.q_net_hi.min_q(z_hi_pi, u_hi_pi)

        pi_hi_rl = (-(q_hi_pi / s_hi + self.entropy_coef * pi_hi_ent) * hi_w).sum() / hi_w_sum
        bc_hi_loss = z_hi_pi.new_zeros(())
        if self.bc_coef > 0.0:
            pi_hi_mean = self.policy_prior_hi.deterministic(z_hi_pi, return_physical=False)
            with torch.no_grad():
                q_hi_data = self.q_net_hi.min_q(z_hi_pi, u_seq_data)
                adv_hi = (q_hi_data - q_hi_pi.detach()) / s_hi
                w_bc_hi = (
                    torch.exp(torch.clamp(self.awr_beta * adv_hi, -3.0, 1.5)).clamp(0.05, 2.5)
                    * (1.0 - term_hi)
                )
            bc_hi_loss = (
                (pi_hi_mean - act_norm_hi_mean).pow(2).mean(dim=-1) * w_bc_hi * hi_w
            ).sum() / hi_w_sum
        pi_hi_loss = pi_hi_rl + self.bc_coef * bc_hi_loss

        with torch.no_grad():
            scale_hi_batch = torch.maximum(
                q_hi_pi.abs().mean(), q_hi_pi.std(unbiased=False) * 2.0
            ).clamp_min(1.0)
            self.q_scale_hi.mul_(0.99).add_(scale_hi_batch, alpha=0.01)

        ent_mean = float(0.5 * (pi_lo_ent.mean().item() + pi_hi_ent.mean().item()))
        bc_mean = float((bc_lo_loss + bc_hi_loss).item())
        return pi_lo_loss + pi_hi_loss, ent_mean, bc_mean

    def compute_loss(
        self, batch: dict[str, torch.Tensor], rl_enabled: bool = True
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute combined loss (convenient for tests/diagnostics)."""
        wm_q_loss, ctx, metrics = self._compute_wm_and_q_losses(batch, rl_enabled=rl_enabled)
        if rl_enabled:
            pi_loss, ent_mean, bc_mean = self._compute_policy_loss(ctx)
            total_loss = wm_q_loss + pi_loss
            metrics["loss_pi"] = float(pi_loss.item())
            metrics["entropy"] = ent_mean
            metrics["bc_loss"] = bc_mean
        else:
            total_loss = wm_q_loss
            metrics["loss_pi"] = float(wm_q_loss.item())
            metrics["entropy"] = float(metrics["z_lo_std"])
            metrics["bc_loss"] = 0.0
        metrics["q_scale_lo"] = float(self.q_scale_lo.item())
        metrics["q_scale_hi"] = float(self.q_scale_hi.item())
        return total_loss, metrics

    def update_from_replay(
        self,
        replay: Any,
        optimizer: torch.optim.Optimizer,
        algo_cfg: dict[str, Any],
    ) -> dict[str, float]:
        batch_size = int(algo_cfg.get("batch_size", 64))
        horizon = int(algo_cfg.get("horizon", self.horizon))
        if horizon < self.macro_stride:
            horizon = self.horizon
        grad_steps = int(algo_cfg.get("grad_steps_per_iter", 16))
        max_grad_norm = float(algo_cfg.get("max_grad_norm", 20.0))
        stage_balanced = bool(algo_cfg.get("stage_balanced", False))

        if not replay.can_sample(horizon):
            return {"loss_pi": 0.0, "loss_v": 0.0, "entropy": 0.0}

        frozen_for_pi = [
            *self.q_net_lo.parameters(),
            *self.q_net_hi.parameters(),
            *self.wm.macro_action_encoder.parameters(),
        ]

        agg: dict[str, list[float]] = {}
        for _ in range(grad_steps):
            rl_enabled = self._session_grad_steps >= self.wm_pretrain_steps
            batch = replay.sample_sequences(
                batch_size=batch_size, horizon=horizon, stage_balanced=stage_balanced
            )
            wm_q_loss, ctx, metrics = self._compute_wm_and_q_losses(batch, rl_enabled=rl_enabled)
            if not torch.isfinite(wm_q_loss):
                continue

            optimizer.zero_grad()
            wm_q_loss.backward()

            if rl_enabled:
                # Freeze Q networks & MacroActionEncoder during policy-prior backward pass
                prev_flags = [p.requires_grad for p in frozen_for_pi]
                for p in frozen_for_pi:
                    p.requires_grad_(False)
                try:
                    pi_loss, ent_mean, bc_mean = self._compute_policy_loss(ctx)
                    if torch.isfinite(pi_loss):
                        pi_loss.backward()
                        metrics["loss_pi"] = float(pi_loss.item())
                        metrics["entropy"] = ent_mean
                        metrics["bc_loss"] = bc_mean
                    else:
                        metrics["loss_pi"] = 0.0
                        metrics["entropy"] = 0.0
                        metrics["bc_loss"] = 0.0
                finally:
                    for p, flag in zip(frozen_for_pi, prev_flags):
                        p.requires_grad_(flag)
            else:
                metrics["loss_pi"] = float(wm_q_loss.item())
                metrics["entropy"] = float(metrics["z_lo_std"])
                metrics["bc_loss"] = 0.0

            metrics["q_scale_lo"] = float(self.q_scale_lo.item())
            metrics["q_scale_hi"] = float(self.q_scale_hi.item())

            nn.utils.clip_grad_norm_(self.parameters(), max_grad_norm)
            optimizer.step()
            self._session_grad_steps += 1
            self.grad_step_count.add_(1)

            self.wm.update_ema()
            with torch.no_grad():
                for net, tgt in (
                    (self.q_net_lo, self.target_q_net_lo),
                    (self.q_net_hi, self.target_q_net_hi),
                ):
                    for p, p_tgt in zip(net.parameters(), tgt.parameters()):
                        p_tgt.data.mul_(1.0 - self.q_ema_tau).add_(p.data, alpha=self.q_ema_tau)

            for k_m, v_m in metrics.items():
                agg.setdefault(k_m, []).append(v_m)

        return (
            {k_m: float(sum(vs) / len(vs)) for k_m, vs in agg.items()}
            if agg
            else {"loss_pi": 0.0, "loss_v": 0.0, "entropy": 0.0}
        )


def build_hjepa_tdmpc2_from_cfg(
    obs_dim: int,
    act_dim: int,
    algo_cfg: dict[str, Any],
    robot_cfg: RobotConfig | None = None,
) -> HJEPATDMPC2Agent:
    macro_stride = int(algo_cfg.get("macro_stride", 5))
    macro_horizon = int(algo_cfg.get("macro_horizon", 4))
    return HJEPATDMPC2Agent(
        obs_dim=obs_dim,
        act_dim=act_dim,
        latent_dim_lo=int(algo_cfg.get("latent_dim_lo", 128)),
        latent_dim_hi=int(algo_cfg.get("latent_dim_hi", 128)),
        macro_stride=macro_stride,
        macro_act_dim=int(algo_cfg.get("macro_act_dim", 32)),
        predictor_hidden=int(algo_cfg.get("predictor_hidden", 256)),
        ema_tau=float(algo_cfg.get("ema_tau", 0.99)),
        q_ema_tau=float(algo_cfg.get("q_ema_tau", 0.01)),
        sigreg_coef=float(algo_cfg.get("sigreg_coef", 0.25)),
        pred_decay_lo=float(algo_cfg.get("pred_decay_lo", 0.90)),
        pred_decay_hi=float(algo_cfg.get("pred_decay_hi", 0.90)),
        macro_loss_weight=float(algo_cfg.get("macro_loss_weight", 1.0)),
        use_recurrent_belief=bool(algo_cfg.get("use_recurrent_belief", True)),
        num_bins=int(algo_cfg.get("num_bins", 101)),
        vmin=float(algo_cfg.get("vmin", -10.0)),
        vmax=float(algo_cfg.get("vmax", 10.0)),
        gamma=float(algo_cfg.get("gamma", 0.99)),
        jepa_coef=float(algo_cfg.get("jepa_coef", 2.0)),
        reward_coef=float(algo_cfg.get("reward_coef", 1.0)),
        done_coef=float(algo_cfg.get("done_coef", 0.5)),
        value_coef=float(algo_cfg.get("value_coef", 0.5)),
        entropy_coef=float(algo_cfg.get("entropy_coef", 0.01)),
        bc_coef=float(algo_cfg.get("bc_coef", 0.50)),
        awr_beta=float(algo_cfg.get("awr_beta", 1.0)),
        cql_coef=float(algo_cfg.get("cql_coef", 0.05)),
        macro_horizon=macro_horizon,
        planner_macro_steps=int(algo_cfg.get("planner_macro_steps", 3)),
        planner_samples=int(algo_cfg.get("planner_samples", 128)),
        planner_elites=int(algo_cfg.get("planner_elites", 24)),
        planner_iterations=int(algo_cfg.get("planner_iterations", 3)),
        rollout_planner_samples=int(algo_cfg.get("rollout_planner_samples", 64)),
        rollout_planner_elites=int(algo_cfg.get("rollout_planner_elites", 16)),
        rollout_planner_iterations=int(algo_cfg.get("rollout_planner_iterations", 2)),
        num_pi_trajs=int(algo_cfg.get("num_pi_trajs", 16)),
        temperature=float(algo_cfg.get("temperature", 0.5)),
        wm_pretrain_steps=int(algo_cfg.get("wm_pretrain_steps", 0)),
        use_planner=bool(algo_cfg.get("use_planner", True)),
        robot_cfg=robot_cfg,
    )
