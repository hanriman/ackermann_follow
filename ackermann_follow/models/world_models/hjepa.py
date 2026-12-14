"""
Hierarchical Joint-Embedding Predictive Architecture (H-JEPA) World Model for AckBot.

Two-level multi-timescale latent world model:
  - Level 1 (Micro, dt = 0.05 s):
      * SpatialSensorEncoder + online_proj_lo + optional GRU belief -> z_lo_t
      * Top-down conditioned micro dynamics: z_hat_lo_{t+1} = P_lo(z_lo_t, a_t, z_hi_ctx)
      * Stop-gradient EMA target encoder: z_tgt_lo_{t+1} = EMA_lo(o_{t+1})
  - Level 2 (Macro, dT = K * 0.05 s, default K = 5 -> 0.25 s/hop):
      * Abstract encoder: z_hi = online_proj_hi(z_lo)
      * MacroActionEncoder(a_{mK : (m+1)K}) -> u_m
      * Macro dynamics: z_hat_hi_{m+1} = P_hi(z_hi_m, u_m)
      * Stop-gradient EMA macro target: z_tgt_hi_{m+1} = EMA_hi(EMA_lo(o_{(m+1)K}))
  - Real-valued Epps-Pulley SIGReg collapse prevention applied at BOTH levels (CPU/MPS/CUDA safe).
"""

from __future__ import annotations

import copy
import math

import torch
import torch.nn.functional as F
from torch import nn

from ackermann_follow.config import RobotConfig, get_robot_config
from ackermann_follow.models.encoders import SpatialSensorEncoder, layer_init
from ackermann_follow.models.world_models.lewm_jepa import sigreg_epps_pulley_loss


class MacroActionEncoder(nn.Module):
    """Encodes a K-step sequence of normalized micro actions `[..., K, act_dim]` into `u_m`."""

    def __init__(self, act_dim: int = 2, macro_stride: int = 5, out_dim: int = 32) -> None:
        super().__init__()
        self.act_dim = int(act_dim)
        self.macro_stride = int(macro_stride)
        self.out_dim = int(out_dim)
        in_dim = (self.macro_stride + 1) * self.act_dim
        self.net = nn.Sequential(
            layer_init(nn.Linear(in_dim, 64)),
            nn.LayerNorm(64),
            nn.Mish(),
            layer_init(nn.Linear(64, self.out_dim)),
            nn.LayerNorm(self.out_dim),
        )

    def forward(self, action_chunk: torch.Tensor) -> torch.Tensor:
        """
        Args:
            action_chunk: `[..., K, act_dim]` normalized actions in `[-1, 1]`.
        Returns:
            macro_action_emb: `[..., out_dim]`.
        """
        orig_prefix = action_chunk.shape[:-2]
        k, a_dim = action_chunk.shape[-2], action_chunk.shape[-1]
        if k != self.macro_stride:
            raise ValueError(f"Expected macro chunk length {self.macro_stride}, got {k}.")
        flat = action_chunk.reshape(*orig_prefix, k * a_dim)
        mean_a = action_chunk.mean(dim=-2)
        feats = torch.cat([flat, mean_a], dim=-1)
        return self.net(feats)

    def encode_constant(self, macro_action: torch.Tensor) -> torch.Tensor:
        """Tile a compact `[..., act_dim]` macro action across K steps and encode identically."""
        chunk = macro_action.unsqueeze(-2).expand(
            *macro_action.shape[:-1], self.macro_stride, self.act_dim
        )
        return self.forward(chunk)


class HJEPAWorldModel(nn.Module):
    """Two-level Hierarchical JEPA world model with EMA target encoders and dual-level SIGReg."""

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
        sigreg_coef: float = 0.25,
        pred_decay_lo: float = 0.90,
        pred_decay_hi: float = 0.90,
        macro_loss_weight: float = 1.0,
        use_recurrent_belief: bool = True,
        robot_cfg: RobotConfig | None = None,
    ) -> None:
        super().__init__()
        cfg = robot_cfg if robot_cfg is not None else get_robot_config()
        self.robot_cfg = cfg
        self.obs_dim = int(obs_dim if obs_dim is not None else cfg.obs_dim)
        self.act_dim = int(act_dim)
        self.latent_dim_lo = int(latent_dim_lo)
        self.latent_dim_hi = int(latent_dim_hi)
        self.latent_dim = self.latent_dim_lo  # WorldModelProtocol compatibility
        self.macro_stride = int(macro_stride)
        self.macro_act_dim = int(macro_act_dim)
        self.ema_tau = float(ema_tau)
        self.sigreg_coef = float(sigreg_coef)
        self.pred_decay_lo = float(pred_decay_lo)
        self.pred_decay_hi = float(pred_decay_hi)
        self.macro_loss_weight = float(macro_loss_weight)
        self.use_recurrent_belief = bool(use_recurrent_belief)

        # Level 1 (Micro) online encoder: SpatialSensorEncoder (490 -> 128) + projection
        self.online_backbone = SpatialSensorEncoder(
            obs_dim=self.obs_dim,
            latent_dim=128,
            robot_cfg=cfg,
        )
        self.online_proj_lo = nn.Sequential(
            layer_init(nn.Linear(128, self.latent_dim_lo)),
            nn.LayerNorm(self.latent_dim_lo),
        )

        # Level 2 (Macro) abstract encoder: z_lo -> z_hi
        self.online_proj_hi = nn.Sequential(
            layer_init(nn.Linear(self.latent_dim_lo, self.latent_dim_hi)),
            nn.LayerNorm(self.latent_dim_hi),
            nn.Mish(),
            layer_init(nn.Linear(self.latent_dim_hi, self.latent_dim_hi)),
            nn.LayerNorm(self.latent_dim_hi),
        )

        # Stop-gradient EMA target encoders (both levels)
        self.target_backbone = copy.deepcopy(self.online_backbone)
        self.target_proj_lo = copy.deepcopy(self.online_proj_lo)
        self.target_proj_hi = copy.deepcopy(self.online_proj_hi)
        for mod in (self.target_backbone, self.target_proj_lo, self.target_proj_hi):
            for p in mod.parameters():
                p.requires_grad_(False)

        # Optional recurrent micro belief for POMDP occlusion memory
        if self.use_recurrent_belief:
            self.belief_gru_lo = nn.GRU(self.latent_dim_lo + self.act_dim, self.latent_dim_lo)
            for name, param in self.belief_gru_lo.named_parameters():
                if "bias" in name:
                    nn.init.constant_(param, 0.0)
                elif "weight" in name:
                    nn.init.orthogonal_(param, 1.0)
            self.belief_fuse_lo = nn.Sequential(
                layer_init(nn.Linear(self.latent_dim_lo * 2, self.latent_dim_lo)),
                nn.LayerNorm(self.latent_dim_lo),
            )
        else:
            self.belief_gru_lo = None
            self.belief_fuse_lo = None

        # Macro action encoder over K micro actions
        self.macro_action_encoder = MacroActionEncoder(
            act_dim=self.act_dim,
            macro_stride=self.macro_stride,
            out_dim=self.macro_act_dim,
        )

        # Level 1 Micro Dynamics Predictor: P_lo(z_lo, a_norm, z_hi_ctx) -> z_lo_{t+1}
        self.predictor_lo_net = nn.Sequential(
            layer_init(
                nn.Linear(self.latent_dim_lo + self.act_dim + self.latent_dim_hi, predictor_hidden)
            ),
            nn.LayerNorm(predictor_hidden),
            nn.Mish(),
            layer_init(nn.Linear(predictor_hidden, predictor_hidden)),
            nn.LayerNorm(predictor_hidden),
            nn.Mish(),
            layer_init(nn.Linear(predictor_hidden, self.latent_dim_lo), std=0.5),
        )
        self.predictor_lo_norm = nn.LayerNorm(self.latent_dim_lo)

        # Level 2 Macro Dynamics Predictor: P_hi(z_hi, u_m) -> z_hi_{m+1}
        self.predictor_hi_net = nn.Sequential(
            layer_init(nn.Linear(self.latent_dim_hi + self.macro_act_dim, predictor_hidden)),
            nn.LayerNorm(predictor_hidden),
            nn.Mish(),
            layer_init(nn.Linear(predictor_hidden, predictor_hidden)),
            nn.LayerNorm(predictor_hidden),
            nn.Mish(),
            layer_init(nn.Linear(predictor_hidden, self.latent_dim_hi), std=0.5),
        )
        self.predictor_hi_norm = nn.LayerNorm(self.latent_dim_hi)

    def encode_lo(self, obs: torch.Tensor) -> torch.Tensor:
        """Encode observation `[..., obs_dim]` to online micro latent `[..., D_lo]`."""
        return self.online_proj_lo(self.online_backbone(obs))

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        """WorldModelProtocol alias for micro encoding."""
        return self.encode_lo(obs)

    def encode_hi_from_lo(self, z_lo: torch.Tensor) -> torch.Tensor:
        """Project micro latent `[..., D_lo]` to abstract macro latent `[..., D_hi]`."""
        return self.online_proj_hi(z_lo)

    @torch.no_grad()
    def encode_target_lo(self, obs: torch.Tensor) -> torch.Tensor:
        """Stop-gradient EMA micro target latent."""
        return self.target_proj_lo(self.target_backbone(obs))

    @torch.no_grad()
    def encode_target_hi(self, obs: torch.Tensor) -> torch.Tensor:
        """Stop-gradient EMA macro target latent."""
        return self.target_proj_hi(self.encode_target_lo(obs))

    def init_belief(self, batch_size: int, device: torch.device) -> torch.Tensor | None:
        if not self.use_recurrent_belief:
            return None
        return torch.zeros((1, batch_size, self.latent_dim_lo), dtype=torch.float32, device=device)

    def step_belief(
        self,
        obs: torch.Tensor,
        prev_action_norm: torch.Tensor | None = None,
        belief: torch.Tensor | None = None,
        episode_done: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """
        Compute current `(z_lo, z_hi, next_belief)` for `[B, obs_dim]` step inputs.
        """
        z_obs = self.encode_lo(obs)
        if not self.use_recurrent_belief or self.belief_gru_lo is None or self.belief_fuse_lo is None:
            return z_obs, self.encode_hi_from_lo(z_obs), None

        bsz = z_obs.shape[0]
        if belief is None:
            belief = self.init_belief(bsz, z_obs.device)
        if prev_action_norm is None:
            prev_action_norm = torch.zeros(
                (bsz, self.act_dim), dtype=z_obs.dtype, device=z_obs.device
            )

        gru_in = torch.cat([z_obs, prev_action_norm], dim=-1).unsqueeze(0)
        gru_out, next_belief = self.belief_gru_lo(gru_in, belief)
        if episode_done is not None:
            mask = (1.0 - episode_done).view(1, bsz, 1)
            next_belief = next_belief * mask
        z_lo = z_obs + self.belief_fuse_lo(torch.cat([z_obs, gru_out.squeeze(0)], dim=-1))
        z_hi = self.encode_hi_from_lo(z_lo)
        return z_lo, z_hi, next_belief

    def encode_sequence(
        self,
        obs_seq: torch.Tensor,
        actions_norm_seq: torch.Tensor,
        episode_dones: torch.Tensor | None = None,
        init_belief: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Encode `[H, B, obs_dim]` sequence into `(z_lo_obs, z_lo_state, z_hi_obs, z_hi_state)`.
        """
        horizon, bsz, _ = obs_seq.shape
        z_lo_obs = self.encode_lo(obs_seq)
        z_hi_obs = self.encode_hi_from_lo(z_lo_obs)
        if not self.use_recurrent_belief or self.belief_gru_lo is None or self.belief_fuse_lo is None:
            return z_lo_obs, z_lo_obs, z_hi_obs, z_hi_obs

        cur_belief = init_belief if init_belief is not None else self.init_belief(bsz, obs_seq.device)
        states_lo = []
        zero_act = torch.zeros((bsz, self.act_dim), dtype=obs_seq.dtype, device=obs_seq.device)
        for t in range(horizon):
            if t == 0:
                prev_a = zero_act
            elif episode_dones is not None:
                prev_a = actions_norm_seq[t - 1] * (1.0 - episode_dones[t - 1]).unsqueeze(-1)
            else:
                prev_a = actions_norm_seq[t - 1]
            gru_in = torch.cat([z_lo_obs[t], prev_a], dim=-1).unsqueeze(0)
            gru_out, cur_belief = self.belief_gru_lo(gru_in, cur_belief)
            z_lo_t = z_lo_obs[t] + self.belief_fuse_lo(torch.cat([z_lo_obs[t], gru_out.squeeze(0)], dim=-1))
            states_lo.append(z_lo_t)
            if episode_dones is not None:
                cur_belief = cur_belief * (1.0 - episode_dones[t]).view(1, bsz, 1)
        z_lo_state = torch.stack(states_lo, dim=0)
        z_hi_state = self.encode_hi_from_lo(z_lo_state)
        return z_lo_obs, z_lo_state, z_hi_obs, z_hi_state

    def predict_next_lo(
        self,
        z_lo: torch.Tensor,
        norm_action: torch.Tensor,
        z_hi_ctx: torch.Tensor,
    ) -> torch.Tensor:
        """Predict next micro latent `z_lo_{t+1}` conditioned on action and macro context."""
        delta = self.predictor_lo_net(torch.cat([z_lo, norm_action, z_hi_ctx], dim=-1))
        return self.predictor_lo_norm(z_lo + delta)

    def predict_next_hi(self, z_hi: torch.Tensor, u_macro: torch.Tensor) -> torch.Tensor:
        """Predict next macro latent `z_hi_{m+1}` (K steps ahead) given macro action embedding `u_m`."""
        delta = self.predictor_hi_net(torch.cat([z_hi, u_macro], dim=-1))
        return self.predictor_hi_norm(z_hi + delta)

    def rollout_lo(
        self,
        z_lo_0: torch.Tensor,
        actions_norm_seq: torch.Tensor,
        z_hi_ctx: torch.Tensor,
    ) -> torch.Tensor:
        """Imagine open-loop micro trajectory `[H_lo, B, D_lo]`."""
        preds = []
        z = z_lo_0
        for t in range(actions_norm_seq.shape[0]):
            z = self.predict_next_lo(z, actions_norm_seq[t], z_hi_ctx)
            preds.append(z)
        return torch.stack(preds, dim=0)

    def rollout_hi(self, z_hi_0: torch.Tensor, u_macro_seq: torch.Tensor) -> torch.Tensor:
        """Imagine open-loop macro trajectory `[H_hi, B, D_hi]`."""
        preds = []
        z = z_hi_0
        for m in range(u_macro_seq.shape[0]):
            z = self.predict_next_hi(z, u_macro_seq[m])
            preds.append(z)
        return torch.stack(preds, dim=0)

    @torch.no_grad()
    def update_ema(self, tau: float | None = None) -> None:
        """Polyak average update for both micro and macro EMA target encoders."""
        m = self.ema_tau if tau is None else float(tau)
        for src, dst in (
            (self.online_backbone, self.target_backbone),
            (self.online_proj_lo, self.target_proj_lo),
            (self.online_proj_hi, self.target_proj_hi),
        ):
            for p_on, p_tg in zip(src.parameters(), dst.parameters()):
                p_tg.data.mul_(m).add_(p_on.data, alpha=1.0 - m)

    def compute_hjepa_loss(
        self,
        obs_seq: torch.Tensor,
        next_obs_seq: torch.Tensor,
        actions_norm_seq: torch.Tensor,
        valid_mask: torch.Tensor,
        episode_dones: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """
        Compute joint 2-level Hierarchical JEPA loss (Micro + Macro prediction + Dual SIGReg).

        Args:
            obs_seq:          [H_total, B, obs_dim] (H_total >= macro_stride)
            next_obs_seq:     [H_total, B, obs_dim]
            actions_norm_seq: [H_total, B, act_dim] in [-1, 1]
            valid_mask:       [H_total, B]
        """
        h_total, bsz, _ = obs_seq.shape
        k = self.macro_stride
        if h_total < k:
            raise ValueError(f"Sequence horizon {h_total} must be >= macro_stride {k}.")
        n_macro = h_total // k

        z_lo_obs, z_lo_state, z_hi_obs, z_hi_state = self.encode_sequence(
            obs_seq, actions_norm_seq, episode_dones=episode_dones
        )

        # --- Level 1: Micro open-loop rollout over first K steps ---
        z_hi_ctx = z_hi_state[0].detach()
        pred_lo = self.rollout_lo(z_lo_state[0], actions_norm_seq[:k], z_hi_ctx=z_hi_ctx)  # [K, B, D_lo]
        with torch.no_grad():
            tgt_lo = self.encode_target_lo(next_obs_seq[:k])

        lo_step_w = torch.tensor(
            [math.pow(self.pred_decay_lo, t) for t in range(k)],
            dtype=obs_seq.dtype,
            device=obs_seq.device,
        ).unsqueeze(-1)
        lo_weights = valid_mask[:k] * lo_step_w
        lo_err = (F.normalize(pred_lo, dim=-1) - F.normalize(tgt_lo, dim=-1)).pow(2).sum(
            dim=-1
        ) + 0.1 * F.mse_loss(pred_lo, tgt_lo, reduction="none").mean(dim=-1)
        pred_loss_lo = (lo_err * lo_weights).sum() / lo_weights.sum().clamp_min(1.0)

        # Warmed-up micro belief anchor (t_ctx = K) so belief_gru_lo trains on multi-step dynamics
        pred_lo_warm = None
        if self.use_recurrent_belief and self.belief_gru_lo is not None and n_macro >= 2:
            pred_lo_warm = self.rollout_lo(
                z_lo_state[k], actions_norm_seq[k : 2 * k], z_hi_ctx=z_hi_state[k].detach()
            )
            with torch.no_grad():
                tgt_lo_warm = self.encode_target_lo(next_obs_seq[k : 2 * k])
            lo_warm_w = valid_mask[k : 2 * k] * lo_step_w
            if float(lo_warm_w.sum().item()) > 0.5:
                lo_warm_err = (
                    F.normalize(pred_lo_warm, dim=-1) - F.normalize(tgt_lo_warm, dim=-1)
                ).pow(2).sum(dim=-1) + 0.1 * F.mse_loss(
                    pred_lo_warm, tgt_lo_warm, reduction="none"
                ).mean(dim=-1)
                warm_loss_lo = (lo_warm_err * lo_warm_w).sum() / lo_warm_w.sum().clamp_min(1.0)
                pred_loss_lo = 0.5 * (pred_loss_lo + warm_loss_lo)

        # --- Level 2: Macro open-loop rollout over n_macro chunks (each jumping K steps) ---
        used_len = n_macro * k
        act_chunks = (
            actions_norm_seq[:used_len]
            .reshape(n_macro, k, bsz, self.act_dim)
            .permute(0, 2, 1, 3)
            .contiguous()
        )  # [M, B, K, A]
        # Mask any post-reset actions inside terminated/truncated chunks so next-episode actions never leak
        valid_chunks = (
            valid_mask[:used_len]
            .reshape(n_macro, k, bsz)
            .permute(0, 2, 1)
            .unsqueeze(-1)
        )  # [M, B, K, 1]
        u_seq = self.macro_action_encoder(act_chunks * valid_chunks)  # [M, B, D_u]
        pred_hi = self.rollout_hi(z_hi_state[0], u_seq)  # [M, B, D_hi]

        macro_end_idx = [(m + 1) * k - 1 for m in range(n_macro)]
        macro_start_idx = [m * k for m in range(n_macro)]
        with torch.no_grad():
            tgt_hi = self.encode_target_hi(next_obs_seq[macro_end_idx])  # [M, B, D_hi]

        macro_jepa_mask = valid_mask[macro_end_idx]  # [M, B]: 1 only if full K-step chunk stayed in episode
        macro_chunk_mask = valid_mask[macro_start_idx]  # [M, B]: 1 if chunk began validly in episode

        hi_step_w = torch.tensor(
            [math.pow(self.pred_decay_hi, m) for m in range(n_macro)],
            dtype=obs_seq.dtype,
            device=obs_seq.device,
        ).unsqueeze(-1)
        hi_weights = macro_jepa_mask * hi_step_w
        hi_err = (F.normalize(pred_hi, dim=-1) - F.normalize(tgt_hi, dim=-1)).pow(2).sum(
            dim=-1
        ) + 0.1 * F.mse_loss(pred_hi, tgt_hi, reduction="none").mean(dim=-1)
        pred_loss_hi = (hi_err * hi_weights).sum() / hi_weights.sum().clamp_min(1.0)

        if self.use_recurrent_belief and self.belief_gru_lo is not None and n_macro >= 2:
            pred_hi_warm = self.rollout_hi(z_hi_state[k], u_seq[1:])
            hi_warm_w = macro_jepa_mask[1:] * hi_step_w[:-1]
            if float(hi_warm_w.sum().item()) > 0.5:
                hi_warm_err = (
                    F.normalize(pred_hi_warm, dim=-1) - F.normalize(tgt_hi[1:], dim=-1)
                ).pow(2).sum(dim=-1) + 0.1 * F.mse_loss(
                    pred_hi_warm, tgt_hi[1:], reduction="none"
                ).mean(dim=-1)
                warm_loss_hi = (hi_warm_err * hi_warm_w).sum() / hi_warm_w.sum().clamp_min(1.0)
                pred_loss_hi = 0.5 * (pred_loss_hi + warm_loss_hi)

        # --- Dual-level SIGReg collapse prevention ---
        valid_flat = valid_mask > 0.5
        z_lo_valid = z_lo_obs[valid_flat]
        z_hi_valid = z_hi_obs[valid_flat]
        sigreg_lo = (
            sigreg_epps_pulley_loss(z_lo_valid) if z_lo_valid.shape[0] >= 4 else obs_seq.new_zeros(())
        )
        sigreg_hi = (
            sigreg_epps_pulley_loss(z_hi_valid) if z_hi_valid.shape[0] >= 4 else obs_seq.new_zeros(())
        )

        total_loss = (
            pred_loss_lo
            + self.macro_loss_weight * pred_loss_hi
            + self.sigreg_coef * (sigreg_lo + sigreg_hi)
        )
        info = {
            "jepa_pred_lo": pred_loss_lo.detach(),
            "jepa_pred_hi": pred_loss_hi.detach(),
            "sigreg_lo": sigreg_lo.detach(),
            "sigreg_hi": sigreg_hi.detach(),
            "z_lo_state_seq": z_lo_state,
            "z_hi_state_seq": z_hi_state,
            "pred_lo": pred_lo,
            "pred_lo_warm": pred_lo_warm,
            "pred_hi": pred_hi,
            "u_seq": u_seq,
            "macro_jepa_mask": macro_jepa_mask,
            "macro_chunk_mask": macro_chunk_mask,
            "z_lo_std": z_lo_obs.std(dim=(0, 1)).mean().detach(),
            "z_hi_std": z_hi_obs.std(dim=(0, 1)).mean().detach(),
        }
        return total_loss, info
