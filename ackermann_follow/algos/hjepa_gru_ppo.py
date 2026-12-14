"""
H-JEPA + GRU-PPO (`hjepa_gru_ppo`):
Combines a 2-level Hierarchical JEPA world model (micro dt=0.05s + macro dT=K*0.05s)
with Recurrent Spatial PPO over 64-step (3.2 s) BPTT sequences:
  - Micro latent `z_lo` shaped by K-step open-loop micro JEPA + SIGReg
  - Macro latent `z_hi` shaped by M-step open-loop macro JEPA (horizon = K * M = 20 = 1.0 s) + SIGReg
  - Policy GRU integrates `[z_lo, z_hi]` over 64 steps (`3.2 s`) with zeroed resets on `episode_dones`
  - Actor & Critic receive `[z_lo, z_hi, gru_out]` directly (hierarchical residual skip)
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import nn

from ackermann_follow.algos.base import BaseAgent
from ackermann_follow.buffers.rollout import RolloutBuffer
from ackermann_follow.config import RobotConfig, get_robot_config
from ackermann_follow.models.heads import TanhGaussianActor, ValueCritic
from ackermann_follow.models.world_models.hjepa import HJEPAWorldModel


class HJEPAGRUPPOAgent(BaseAgent):
    """Recurrent Spatial PPO backed by a 2-level Hierarchical JEPA latent world model."""

    algo_name = "hjepa_gru_ppo"
    training_mode = "on_policy"

    def __init__(
        self,
        obs_dim: int | None = None,
        act_dim: int = 2,
        latent_dim_lo: int = 128,
        latent_dim_hi: int = 128,
        gru_hidden_dim: int = 128,
        macro_stride: int = 5,
        macro_horizon: int = 4,
        macro_act_dim: int = 32,
        predictor_hidden: int = 256,
        freeze_wm: bool = False,
        jepa_aux_coef: float = 0.25,
        ema_tau: float = 0.99,
        sigreg_coef: float = 0.25,
        pred_decay_lo: float = 0.90,
        pred_decay_hi: float = 0.90,
        macro_loss_weight: float = 1.0,
        robot_cfg: RobotConfig | None = None,
    ) -> None:
        super().__init__(robot_cfg=robot_cfg)
        cfg = self.robot_cfg
        self.obs_dim = int(obs_dim if obs_dim is not None else cfg.obs_dim)
        self.act_dim = int(act_dim)
        self.latent_dim_lo = int(latent_dim_lo)
        self.latent_dim_hi = int(latent_dim_hi)
        self.gru_hidden_dim = int(gru_hidden_dim)
        self.macro_stride = int(macro_stride)
        self.macro_horizon = int(macro_horizon)
        self.macro_act_dim = int(macro_act_dim)
        self.freeze_wm = bool(freeze_wm)
        self.jepa_aux_coef = float(jepa_aux_coef)

        # Temporal memory lives cleanly in `self.gru` (stored in RolloutBuffer across 64-step BPTT);
        # `self.wm` focuses on multi-timescale spatial & predictive latent structure (`z_lo`, `z_hi`).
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
            use_recurrent_belief=False,
            robot_cfg=cfg,
        )
        if self.freeze_wm:
            for p in self.wm.parameters():
                p.requires_grad_(False)

        z_in_dim = self.latent_dim_lo + self.latent_dim_hi
        self.gru = nn.GRU(z_in_dim, self.gru_hidden_dim)
        for name, param in self.gru.named_parameters():
            if "bias" in name:
                nn.init.constant_(param, 0.0)
            elif "weight" in name:
                nn.init.orthogonal_(param, 1.0)

        rep_dim = z_in_dim + self.gru_hidden_dim
        self.critic = ValueCritic(rep_dim, hidden_dims=(128, 64))
        self.actor = TanhGaussianActor(
            rep_dim,
            act_dim=self.act_dim,
            hidden_dims=(128, 64),
            state_dependent_std=False,
            robot_cfg=cfg,
        )

        self._init_kwargs = {
            "obs_dim": self.obs_dim,
            "act_dim": self.act_dim,
            "latent_dim_lo": self.latent_dim_lo,
            "latent_dim_hi": self.latent_dim_hi,
            "gru_hidden_dim": self.gru_hidden_dim,
            "macro_stride": self.macro_stride,
            "macro_horizon": self.macro_horizon,
            "macro_act_dim": self.macro_act_dim,
            "predictor_hidden": int(predictor_hidden),
            "freeze_wm": self.freeze_wm,
            "jepa_aux_coef": self.jepa_aux_coef,
            "ema_tau": float(ema_tau),
            "sigreg_coef": float(sigreg_coef),
            "pred_decay_lo": float(pred_decay_lo),
            "pred_decay_hi": float(pred_decay_hi),
            "macro_loss_weight": float(macro_loss_weight),
        }

    def export_metadata(self) -> dict[str, Any]:
        return dict(self._init_kwargs)

    def load_world_model_weights(self, wm_ckpt_path: str) -> None:
        """Initialize `self.wm` from a pretrained H-JEPA checkpoint (`wm.*` keys)."""
        ckpt = torch.load(wm_ckpt_path, map_location=self.v_min.device, weights_only=False)
        sd = (
            ckpt["model_state_dict"]
            if isinstance(ckpt, dict) and "model_state_dict" in ckpt
            else ckpt
        )
        wm_sd = {k[len("wm.") :]: v for k, v in sd.items() if k.startswith("wm.")}
        if wm_sd:
            self.wm.load_state_dict(wm_sd, strict=False)

    def init_state(self, batch_size: int = 1, device: torch.device | None = None) -> torch.Tensor:
        if device is None:
            device = self.v_min.device
        return torch.zeros((1, batch_size, self.gru_hidden_dim), dtype=torch.float32, device=device)

    def _encode_features(
        self,
        obs: torch.Tensor,
        hx: torch.Tensor | None = None,
        episode_dones: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        is_seq = obs.dim() == 3
        with torch.set_grad_enabled((not self.freeze_wm) and torch.is_grad_enabled()):
            z_lo = self.wm.encode_lo(obs)
            z_hi = self.wm.encode_hi_from_lo(z_lo)
        if self.freeze_wm:
            z_lo = z_lo.detach()
            z_hi = z_hi.detach()
        z_cat = torch.cat([z_lo, z_hi], dim=-1)

        if not is_seq:
            bsz = z_cat.shape[0]
            if hx is None:
                hx = self.init_state(bsz, device=z_cat.device)
            gru_out, next_hx = self.gru(z_cat.unsqueeze(0), hx)
            if episode_dones is not None:
                next_hx = next_hx * (1.0 - episode_dones).view(1, bsz, 1)
            return torch.cat([z_cat, gru_out.squeeze(0)], dim=-1), next_hx

        seq_len, bsz, _ = z_cat.shape
        if hx is None:
            hx = self.init_state(bsz, device=z_cat.device)
        if episode_dones is None or not torch.any(episode_dones[:-1] > 0.5):
            gru_seq, next_hx = self.gru(z_cat, hx)
            if episode_dones is not None:
                next_hx = next_hx * (1.0 - episode_dones[-1]).view(1, bsz, 1)
        else:
            outs = []
            cur_hx = hx
            for t in range(seq_len):
                out_t, cur_hx = self.gru(z_cat[t : t + 1], cur_hx)
                outs.append(out_t)
                cur_hx = cur_hx * (1.0 - episode_dones[t]).view(1, bsz, 1)
            gru_seq = torch.cat(outs, dim=0)
            next_hx = cur_hx

        return torch.cat([z_cat, gru_seq], dim=-1), next_hx

    def get_value(
        self,
        obs: torch.Tensor,
        hx: torch.Tensor | None = None,
        episode_dones: torch.Tensor | None = None,
    ) -> torch.Tensor:
        feats, _ = self._encode_features(obs, hx=hx, episode_dones=episode_dones)
        return self.critic(feats)

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        action: torch.Tensor | None = None,
        hx: torch.Tensor | None = None,
        episode_dones: torch.Tensor | None = None,
        return_hidden: bool = False,
        raw_action: torch.Tensor | None = None,
        return_raw_action: bool = False,
    ):
        feats, next_hx = self._encode_features(obs, hx=hx, episode_dones=episode_dones)
        if action is not None and action.dim() == 1:
            action = action.unsqueeze(0)
        if raw_action is not None and raw_action.dim() == 1:
            raw_action = raw_action.unsqueeze(0)

        out_action, log_prob, entropy, u = self.actor.sample(
            feats, raw_action=raw_action, action=action, return_physical=True
        )
        value = self.critic(feats)

        if return_hidden and return_raw_action:
            return out_action, log_prob, entropy, value, next_hx, u
        if return_hidden:
            return out_action, log_prob, entropy, value, next_hx
        if return_raw_action:
            return out_action, log_prob, entropy, value, u
        return out_action, log_prob, entropy, value

    @torch.no_grad()
    def act(
        self,
        obs: torch.Tensor,
        state: torch.Tensor | None = None,
        deterministic: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        feats, next_hx = self._encode_features(obs, hx=state)
        if deterministic:
            return self.actor.deterministic(feats, return_physical=True), next_hx
        action, _, _, _ = self.actor.sample(feats, return_physical=True)
        return action, next_hx

    def update_on_policy(
        self,
        buffer: RolloutBuffer,
        optimizer: torch.optim.Optimizer,
        algo_cfg: dict[str, Any],
    ) -> dict[str, float]:
        """Run PPO epochs with 64-step BPTT + boundary-safe 2-level H-JEPA auxiliary loss."""
        n_epochs = int(algo_cfg.get("n_epochs", 6))
        seq_len = int(algo_cfg.get("seq_len", 64))
        num_mini_batches = int(algo_cfg.get("num_mini_batches", 8))
        clip_range = float(algo_cfg.get("clip_range", 0.2))
        clip_range_vf = float(algo_cfg.get("clip_range_vf", 5.0))
        ent_coef = float(algo_cfg.get("ent_coef", 0.001))
        vf_coef = float(algo_cfg.get("vf_coef", 0.05))
        max_grad_norm = float(algo_cfg.get("max_grad_norm", 0.5))
        target_kl = float(algo_cfg.get("target_kl", 0.03))

        b_adv_all = buffer.advantages
        buffer.advantages = (b_adv_all - b_adv_all.mean()) / (b_adv_all.std() + 1e-8)

        pg_losses, val_losses, entropy_losses = [], [], []
        jepa_losses, jepa_lo_list, jepa_hi_list = [], [], []
        sig_lo_list, sig_hi_list, z_lo_stds, z_hi_stds = [], [], [], []

        k = self.macro_stride
        target_h = self.macro_stride * self.macro_horizon
        use_next = bool(buffer.has_next_obs)

        for _ in range(n_epochs):
            epoch_kls = []
            for batch in buffer.get_recurrent_batches(
                num_mini_batches=num_mini_batches,
                seq_len=seq_len,
                include_raw_actions=True,
                include_next_obs=use_next,
            ):
                if use_next:
                    (
                        b_obs,
                        b_actions,
                        b_logprobs,
                        b_adv,
                        b_returns,
                        b_vals,
                        b_init_hx,
                        b_ep_dones,
                        b_raw_actions,
                        b_next_obs,
                    ) = batch
                else:
                    (
                        b_obs,
                        b_actions,
                        b_logprobs,
                        b_adv,
                        b_returns,
                        b_vals,
                        b_init_hx,
                        b_ep_dones,
                        b_raw_actions,
                    ) = batch
                    b_next_obs = None
                _, new_logprob, entropy, new_value = self.get_action_and_value(
                    b_obs,
                    action=b_actions,
                    raw_action=b_raw_actions,
                    hx=b_init_hx,
                    episode_dones=b_ep_dones,
                )

                new_logprob_f = new_logprob.reshape(-1)
                b_logprobs_f = b_logprobs.reshape(-1)
                b_adv_f = b_adv.reshape(-1)
                b_returns_f = b_returns.reshape(-1)
                b_vals_f = b_vals.reshape(-1)
                new_value_f = new_value.reshape(-1)
                entropy_f = entropy.reshape(-1)

                logratio = torch.clamp(new_logprob_f - b_logprobs_f, -20.0, 20.0)
                with torch.no_grad():
                    approx_kl = ((logratio.exp() - 1) - logratio).mean()
                    epoch_kls.append(approx_kl.item())

                ratio = logratio.exp()
                pg_loss1 = -b_adv_f * ratio
                pg_loss2 = -b_adv_f * torch.clamp(ratio, 1.0 - clip_range, 1.0 + clip_range)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                v_loss_unclipped = (new_value_f - b_returns_f) ** 2
                v_clipped = b_vals_f + torch.clamp(
                    new_value_f - b_vals_f, -clip_range_vf, clip_range_vf
                )
                v_loss_clipped = (v_clipped - b_returns_f) ** 2
                v_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()
                entropy_loss = entropy_f.mean()

                loss = pg_loss + vf_coef * v_loss - ent_coef * entropy_loss

                # Auxiliary 2-level H-JEPA (micro + macro) over a randomly offset boundary-safe window
                seq_t = b_obs.shape[0]
                max_len = seq_t if b_next_obs is not None else (seq_t - 1)
                max_valid_h = (max_len // k) * k
                j_horizon = min(target_h, max_valid_h)
                if (not self.freeze_wm) and self.jepa_aux_coef > 0.0 and j_horizon >= k:
                    max_start = max_len - j_horizon
                    t0 = int(torch.randint(0, max_start + 1, (1,)).item()) if max_start > 0 else 0
                    obs_sub = b_obs[t0 : t0 + j_horizon]
                    act_norm = self.unscale_action(b_actions[t0 : t0 + j_horizon]).clamp(-1.0, 1.0)
                    ep_sub = b_ep_dones[t0 : t0 + j_horizon]

                    valid_mask = torch.ones_like(ep_sub)
                    if b_next_obs is not None:
                        next_obs_sub = b_next_obs[t0 : t0 + j_horizon]
                        for t in range(1, j_horizon):
                            valid_mask[t] = valid_mask[t - 1] * (1.0 - ep_sub[t - 1])
                    else:
                        next_obs_sub = b_obs[t0 + 1 : t0 + 1 + j_horizon]
                        valid_mask[0] = 1.0 - ep_sub[0]
                        for t in range(1, j_horizon):
                            valid_mask[t] = valid_mask[t - 1] * (1.0 - ep_sub[t])

                    if float(valid_mask.sum().item()) >= 1.0:
                        jepa_loss, j_info = self.wm.compute_hjepa_loss(
                            obs_seq=obs_sub,
                            next_obs_seq=next_obs_sub,
                            actions_norm_seq=act_norm,
                            valid_mask=valid_mask,
                            episode_dones=ep_sub,
                        )
                        loss = loss + self.jepa_aux_coef * jepa_loss
                        jepa_losses.append(float(jepa_loss.item()))
                        jepa_lo_list.append(float(j_info["jepa_pred_lo"].item()))
                        jepa_hi_list.append(float(j_info["jepa_pred_hi"].item()))
                        sig_lo_list.append(float(j_info["sigreg_lo"].item()))
                        sig_hi_list.append(float(j_info["sigreg_hi"].item()))
                        z_lo_stds.append(float(j_info["z_lo_std"].item()))
                        z_hi_stds.append(float(j_info["z_hi_std"].item()))

                if not torch.isfinite(loss):
                    continue

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.parameters(), max_grad_norm)
                optimizer.step()
                if not self.freeze_wm:
                    self.wm.update_ema()

                pg_losses.append(pg_loss.item())
                val_losses.append(v_loss.item())
                entropy_losses.append(entropy_loss.item())

            if len(epoch_kls) > 0 and float(np.mean(epoch_kls)) > target_kl:
                break

        return {
            "loss_pi": float(np.mean(pg_losses)) if pg_losses else 0.0,
            "loss_v": float(np.mean(val_losses)) if val_losses else 0.0,
            "entropy": float(np.mean(entropy_losses)) if entropy_losses else 0.0,
            "jepa_aux": float(np.mean(jepa_losses)) if jepa_losses else 0.0,
            "jepa_pred_lo": float(np.mean(jepa_lo_list)) if jepa_lo_list else 0.0,
            "jepa_pred_hi": float(np.mean(jepa_hi_list)) if jepa_hi_list else 0.0,
            "sigreg_lo": float(np.mean(sig_lo_list)) if sig_lo_list else 0.0,
            "sigreg_hi": float(np.mean(sig_hi_list)) if sig_hi_list else 0.0,
            "z_lo_std": float(np.mean(z_lo_stds)) if z_lo_stds else 0.0,
            "z_hi_std": float(np.mean(z_hi_stds)) if z_hi_stds else 0.0,
        }


def build_hjepa_gru_ppo_from_cfg(
    obs_dim: int,
    act_dim: int,
    algo_cfg: dict[str, Any],
    robot_cfg: RobotConfig | None = None,
) -> HJEPAGRUPPOAgent:
    cfg = robot_cfg if robot_cfg is not None else get_robot_config()
    return HJEPAGRUPPOAgent(
        obs_dim=obs_dim,
        act_dim=act_dim,
        latent_dim_lo=int(algo_cfg.get("latent_dim_lo", 128)),
        latent_dim_hi=int(algo_cfg.get("latent_dim_hi", 128)),
        gru_hidden_dim=int(algo_cfg.get("gru_hidden_dim", 128)),
        macro_stride=int(algo_cfg.get("macro_stride", 5)),
        macro_horizon=int(algo_cfg.get("macro_horizon", 4)),
        macro_act_dim=int(algo_cfg.get("macro_act_dim", 32)),
        predictor_hidden=int(algo_cfg.get("predictor_hidden", 256)),
        freeze_wm=bool(algo_cfg.get("freeze_wm", False)),
        jepa_aux_coef=float(algo_cfg.get("jepa_aux_coef", 0.25)),
        ema_tau=float(algo_cfg.get("ema_tau", 0.99)),
        sigreg_coef=float(algo_cfg.get("sigreg_coef", 0.25)),
        pred_decay_lo=float(algo_cfg.get("pred_decay_lo", 0.90)),
        pred_decay_hi=float(algo_cfg.get("pred_decay_hi", 0.90)),
        macro_loss_weight=float(algo_cfg.get("macro_loss_weight", 1.0)),
        robot_cfg=cfg,
    )
