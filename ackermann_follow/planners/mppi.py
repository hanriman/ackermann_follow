"""Model Predictive Path Integral (MPPI) planner in JEPA latent space (CPU/MPS/CUDA safe)."""

from __future__ import annotations

from typing import Callable

import torch


def _sample_pi_step(
    *latents: torch.Tensor,
    bsz: int,
    n_pi: int,
    act_dim: int,
    det_fn: Callable[..., torch.Tensor],
    sample_fn: Callable[..., torch.Tensor] | None,
) -> torch.Tensor:
    """Sample 1 deterministic + (n_pi - 1) stochastic policy-prior actions in [-1, 1]."""
    if n_pi == 1:
        return torch.clamp(det_fn(*latents), -1.0, 1.0)
    grids = [z.view(bsz, n_pi, z.shape[-1]) for z in latents]
    a_det = torch.clamp(det_fn(*(g[:, 0, :] for g in grids)), -1.0, 1.0).unsqueeze(1)
    z_rest = [g[:, 1:, :].reshape(bsz * (n_pi - 1), g.shape[-1]) for g in grids]
    if sample_fn is not None:
        a_sto = torch.clamp(sample_fn(*z_rest), -1.0, 1.0)
    else:
        a_mean = det_fn(*z_rest)
        a_sto = torch.clamp(a_mean + 0.15 * torch.randn_like(a_mean), -1.0, 1.0)
    return torch.cat([a_det, a_sto.view(bsz, n_pi - 1, act_dim)], dim=1).reshape(bsz * n_pi, act_dim)


class MPPIPlanner:
    """
    Batched MPPI trajectory optimizer over a learned latent dynamics model.

    Supports both:
      - Pure LeWM planning (random Gaussian action sequences scored by RewardHead)
      - TD-MPC2 planning (mixture of PolicyPrior rollouts + Gaussian perturbations scored by R + gamma^H Q)
    """

    def __init__(
        self,
        act_dim: int = 2,
        horizon: int = 6,
        num_samples: int = 256,
        num_elites: int = 32,
        num_iterations: int = 4,
        num_pi_trajs: int = 16,
        temperature: float = 0.5,
        gamma: float = 0.99,
        min_std: float = 0.05,
        max_std: float = 1.2,
    ) -> None:
        self.act_dim = int(act_dim)
        self.horizon = int(horizon)
        self.num_samples = int(num_samples)
        self.num_elites = min(int(num_elites), int(num_samples))
        self.num_iterations = int(num_iterations)
        self.num_pi_trajs = min(int(num_pi_trajs), int(num_samples))
        self.temperature = float(temperature)
        self.gamma = float(gamma)
        self.min_std = float(min_std)
        self.max_std = float(max_std)
        self._prev_mean: torch.Tensor | None = None

    def reset(self) -> None:
        self._prev_mean = None

    def reset_mask(self, done_mask: torch.Tensor | list[bool]) -> None:
        if self._prev_mean is None:
            return
        mask = torch.as_tensor(done_mask, dtype=torch.bool, device=self._prev_mean.device)
        if mask.numel() == self._prev_mean.shape[0]:
            self._prev_mean[mask] = 0.0

    @torch.no_grad()
    def plan(
        self,
        z0: torch.Tensor,
        predict_next_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        reward_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        value_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
        policy_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        policy_sample_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        termination_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        deterministic: bool = True,
    ) -> torch.Tensor:
        """
        Plan normalized actions in `[-1, 1]` for a batch `z0 [B, D]`.

        Returns:
            norm_action: `[B, act_dim]` in `[-1, 1]`.
        """
        bsz, latent_dim = z0.shape
        device = z0.device
        dtype = z0.dtype

        mean = torch.zeros((bsz, self.horizon, self.act_dim), dtype=dtype, device=device)
        if self._prev_mean is not None and self._prev_mean.shape == mean.shape:
            mean[:, :-1] = self._prev_mean[:, 1:]
        std = torch.full((bsz, self.horizon, self.act_dim), self.max_std, dtype=dtype, device=device)

        n_pi = self.num_pi_trajs if policy_fn is not None else 0
        n_gauss = self.num_samples - n_pi

        # Precompute policy-guided trajectories: 1 deterministic mean + (n_pi - 1) stochastic samples
        pi_actions = None
        if n_pi > 0 and policy_fn is not None:
            pi_acts_list = []
            z_pi = z0.unsqueeze(1).expand(bsz, n_pi, latent_dim).reshape(bsz * n_pi, latent_dim)
            for _ in range(self.horizon):
                a_pi = _sample_pi_step(
                    z_pi,
                    bsz=bsz,
                    n_pi=n_pi,
                    act_dim=self.act_dim,
                    det_fn=policy_fn,
                    sample_fn=policy_sample_fn,
                )
                pi_acts_list.append(a_pi.view(bsz, n_pi, self.act_dim))
                z_pi = predict_next_fn(z_pi, a_pi)
            pi_actions = torch.stack(pi_acts_list, dim=2)  # [B, n_pi, H, A]

        best_actions = torch.zeros((bsz, self.act_dim), dtype=dtype, device=device)
        for _ in range(self.num_iterations):
            noise = torch.randn((bsz, n_gauss, self.horizon, self.act_dim), dtype=dtype, device=device)
            gauss_actions = torch.clamp(mean.unsqueeze(1) + std.unsqueeze(1) * noise, -1.0, 1.0)

            if pi_actions is not None:
                actions = torch.cat([pi_actions, gauss_actions], dim=1)  # [B, N, H, A]
            else:
                actions = gauss_actions

            # Evaluate all N candidate trajectories in parallel
            z_cur = z0.unsqueeze(1).expand(bsz, self.num_samples, latent_dim).reshape(
                bsz * self.num_samples, latent_dim
            )
            total_return = torch.zeros((bsz * self.num_samples,), dtype=dtype, device=device)
            alive = torch.ones((bsz * self.num_samples,), dtype=dtype, device=device)
            discount = 1.0

            for t in range(self.horizon):
                a_t = actions[:, :, t, :].reshape(bsz * self.num_samples, self.act_dim)
                r_t = reward_fn(z_cur, a_t)
                total_return = total_return + discount * alive * r_t
                z_cur = predict_next_fn(z_cur, a_t)
                if termination_fn is not None:
                    p_done = termination_fn(z_cur)
                    alive = alive * (1.0 - p_done)
                discount *= self.gamma

            if value_fn is not None:
                a_last = (
                    torch.clamp(policy_fn(z_cur), -1.0, 1.0)
                    if policy_fn is not None
                    else actions[:, :, -1, :].reshape(bsz * self.num_samples, self.act_dim)
                )
                total_return = total_return + discount * alive * value_fn(z_cur, a_last)

            scores = total_return.view(bsz, self.num_samples)  # [B, N]
            elite_vals, elite_idx = torch.topk(scores, k=self.num_elites, dim=1)
            elite_actions = torch.gather(
                actions,
                dim=1,
                index=elite_idx[:, :, None, None].expand(bsz, self.num_elites, self.horizon, self.act_dim),
            )

            max_val = elite_vals.max(dim=1, keepdim=True).values
            weights = torch.exp(self.temperature * (elite_vals - max_val))
            weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-8)

            w_exp = weights[:, :, None, None]
            mean = (w_exp * elite_actions).sum(dim=1)
            var = (w_exp * (elite_actions - mean.unsqueeze(1)) ** 2).sum(dim=1)
            std = torch.clamp(torch.sqrt(var + 1e-6), self.min_std, self.max_std)

        self._prev_mean = mean.detach()
        if deterministic:
            best_actions = mean[:, 0, :]
        else:
            best_actions = torch.clamp(mean[:, 0, :] + std[:, 0, :] * torch.randn_like(mean[:, 0, :]), -1.0, 1.0)
        return torch.clamp(best_actions, -1.0, 1.0)


class HierarchicalMPPIPlanner:
    """
    Two-timescale coupled MPPI planner over an H-JEPA world model.

    Plans `micro_horizon` (K) detailed micro actions (`dt = 0.05 s`) followed by
    `macro_tail_steps` abstract macro actions (`dT = K * 0.05 s` each), achieving
    `K * (1 + macro_tail_steps)` steps of effective lookahead in only
    `K + macro_tail_steps` model forward hops.
    """

    def __init__(
        self,
        act_dim: int = 2,
        micro_horizon: int = 5,
        macro_tail_steps: int = 3,
        macro_stride: int = 5,
        num_samples: int = 256,
        num_elites: int = 32,
        num_iterations: int = 4,
        num_pi_trajs: int = 16,
        temperature: float = 0.5,
        gamma: float = 0.99,
        min_std: float = 0.05,
        max_std: float = 1.2,
    ) -> None:
        self.act_dim = int(act_dim)
        self.micro_horizon = int(micro_horizon)
        self.macro_tail_steps = int(macro_tail_steps)
        self.macro_stride = int(macro_stride)
        self.plan_len = self.micro_horizon + self.macro_tail_steps
        self.num_samples = int(num_samples)
        self.num_elites = min(int(num_elites), int(num_samples))
        self.num_iterations = int(num_iterations)
        self.num_pi_trajs = min(int(num_pi_trajs), int(num_samples))
        self.temperature = float(temperature)
        self.gamma = float(gamma)
        self.gamma_macro = float(gamma) ** self.macro_stride
        self.min_std = float(min_std)
        self.max_std = float(max_std)
        self._prev_mean: torch.Tensor | None = None

    def reset(self) -> None:
        self._prev_mean = None

    def reset_mask(self, done_mask: torch.Tensor | list[bool]) -> None:
        if self._prev_mean is None:
            return
        mask = torch.as_tensor(done_mask, dtype=torch.bool, device=self._prev_mean.device)
        if mask.numel() == self._prev_mean.shape[0]:
            self._prev_mean[mask] = 0.0

    @torch.no_grad()
    def plan(
        self,
        z_lo_0: torch.Tensor,
        z_hi_0: torch.Tensor,
        predict_lo_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
        predict_hi_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        macro_act_chunk_fn: Callable[[torch.Tensor], torch.Tensor],
        macro_act_const_fn: Callable[[torch.Tensor], torch.Tensor],
        reward_lo_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        reward_hi_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        value_hi_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
        value_lo_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
        policy_lo_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
        policy_hi_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        policy_lo_sample_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
        policy_hi_sample_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        term_lo_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        term_hi_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        deterministic: bool = True,
        num_samples_override: int | None = None,
        num_elites_override: int | None = None,
        num_iterations_override: int | None = None,
    ) -> torch.Tensor:
        """
        Plan normalized `[v, steer]` actions in `[-1, 1]` for batch `(z_lo_0, z_hi_0)`.
        """
        bsz, d_lo = z_lo_0.shape
        d_hi = z_hi_0.shape[-1]
        device = z_lo_0.device
        dtype = z_lo_0.dtype

        n_samples = int(num_samples_override) if num_samples_override is not None else self.num_samples
        n_elites = min(
            int(num_elites_override) if num_elites_override is not None else self.num_elites,
            n_samples,
        )
        n_iters = (
            int(num_iterations_override) if num_iterations_override is not None else self.num_iterations
        )

        mean = torch.zeros((bsz, self.plan_len, self.act_dim), dtype=dtype, device=device)
        if self._prev_mean is not None and self._prev_mean.shape == mean.shape:
            # Shift micro segment by 1 step; bridge last micro slot from first macro slot
            if self.micro_horizon > 1:
                mean[:, : self.micro_horizon - 1] = self._prev_mean[:, 1 : self.micro_horizon]
            if self.macro_tail_steps > 0:
                mean[:, self.micro_horizon - 1] = self._prev_mean[:, self.micro_horizon]
                mean[:, self.micro_horizon :] = self._prev_mean[:, self.micro_horizon :]
            else:
                mean[:, self.micro_horizon - 1] = self._prev_mean[:, self.micro_horizon - 1]
        std = torch.full((bsz, self.plan_len, self.act_dim), self.max_std, dtype=dtype, device=device)

        has_pi = policy_lo_fn is not None
        n_pi = min(self.num_pi_trajs, n_samples) if has_pi else 0
        n_gauss = n_samples - n_pi

        # Precompute policy-prior candidate trajectories: 1 deterministic + (n_pi - 1) stochastic
        pi_actions = None
        if n_pi > 0 and policy_lo_fn is not None:
            pi_lo_list = []
            z_lo_pi = z_lo_0.unsqueeze(1).expand(bsz, n_pi, d_lo).reshape(bsz * n_pi, d_lo)
            z_hi_ctx_pi = z_hi_0.unsqueeze(1).expand(bsz, n_pi, d_hi).reshape(bsz * n_pi, d_hi)
            for _ in range(self.micro_horizon):
                a_lo = _sample_pi_step(
                    z_lo_pi,
                    z_hi_ctx_pi,
                    bsz=bsz,
                    n_pi=n_pi,
                    act_dim=self.act_dim,
                    det_fn=policy_lo_fn,
                    sample_fn=policy_lo_sample_fn,
                )
                pi_lo_list.append(a_lo.view(bsz, n_pi, self.act_dim))
                z_lo_pi = predict_lo_fn(z_lo_pi, a_lo, z_hi_ctx_pi)
            pi_lo_chunk = torch.stack(pi_lo_list, dim=2)  # [B, n_pi, H_micro, A]

            if self.macro_tail_steps > 0:
                u0_pi = macro_act_chunk_fn(
                    pi_lo_chunk.reshape(bsz * n_pi, self.micro_horizon, self.act_dim)
                )
                z_hi_pi = predict_hi_fn(z_hi_ctx_pi, u0_pi)
                pi_hi_list = []
                for _ in range(self.macro_tail_steps):
                    if policy_hi_fn is not None:
                        a_hi = _sample_pi_step(
                            z_hi_pi,
                            bsz=bsz,
                            n_pi=n_pi,
                            act_dim=self.act_dim,
                            det_fn=policy_hi_fn,
                            sample_fn=policy_hi_sample_fn,
                        )
                    else:
                        a_hi = pi_lo_list[-1].reshape(bsz * n_pi, self.act_dim)
                    pi_hi_list.append(a_hi.view(bsz, n_pi, self.act_dim))
                    z_hi_pi = predict_hi_fn(z_hi_pi, macro_act_const_fn(a_hi))
                pi_hi_chunk = torch.stack(pi_hi_list, dim=2)  # [B, n_pi, H_macro, A]
                pi_actions = torch.cat([pi_lo_chunk, pi_hi_chunk], dim=2)
            else:
                pi_actions = pi_lo_chunk

        z_lo_exp = z_lo_0.unsqueeze(1).expand(bsz, n_samples, d_lo).reshape(
            bsz * n_samples, d_lo
        )
        z_hi_exp = z_hi_0.unsqueeze(1).expand(bsz, n_samples, d_hi).reshape(
            bsz * n_samples, d_hi
        )

        for _ in range(n_iters):
            noise = torch.randn(
                (bsz, n_gauss, self.plan_len, self.act_dim), dtype=dtype, device=device
            )
            gauss_actions = torch.clamp(mean.unsqueeze(1) + std.unsqueeze(1) * noise, -1.0, 1.0)
            actions = (
                torch.cat([pi_actions, gauss_actions], dim=1)
                if pi_actions is not None
                else gauss_actions
            )

            z_lo_cur = z_lo_exp
            total_return = torch.zeros((bsz * n_samples,), dtype=dtype, device=device)
            alive = torch.ones((bsz * n_samples,), dtype=dtype, device=device)
            discount = 1.0

            # 1. Micro segment: exact step-by-step rollouts
            for t in range(self.micro_horizon):
                a_t = actions[:, :, t, :].reshape(bsz * n_samples, self.act_dim)
                total_return = total_return + discount * alive * reward_lo_fn(z_lo_cur, a_t)
                z_lo_cur = predict_lo_fn(z_lo_cur, a_t, z_hi_exp)
                if term_lo_fn is not None:
                    alive = alive * (1.0 - term_lo_fn(z_lo_cur))
                discount *= self.gamma

            # 2. Macro tail segment: jump K steps per hop for long-horizon lookahead
            if self.macro_tail_steps > 0:
                micro_chunk = actions[:, :, : self.micro_horizon, :].reshape(
                    bsz * n_samples, self.micro_horizon, self.act_dim
                )
                u0 = macro_act_chunk_fn(micro_chunk)
                z_hi_cur = predict_hi_fn(z_hi_exp, u0)

                for m in range(self.macro_tail_steps):
                    a_bar = actions[:, :, self.micro_horizon + m, :].reshape(
                        bsz * n_samples, self.act_dim
                    )
                    u_m = macro_act_const_fn(a_bar)
                    total_return = total_return + discount * alive * reward_hi_fn(z_hi_cur, u_m)
                    z_hi_cur = predict_hi_fn(z_hi_cur, u_m)
                    if term_hi_fn is not None:
                        alive = alive * (1.0 - term_hi_fn(z_hi_cur))
                    discount *= self.gamma_macro

                if value_hi_fn is not None:
                    a_end = (
                        torch.clamp(policy_hi_fn(z_hi_cur), -1.0, 1.0)
                        if policy_hi_fn is not None
                        else actions[:, :, -1, :].reshape(bsz * n_samples, self.act_dim)
                    )
                    total_return = total_return + discount * alive * value_hi_fn(
                        z_hi_cur, macro_act_const_fn(a_end)
                    )
            elif value_lo_fn is not None:
                a_end = (
                    torch.clamp(policy_lo_fn(z_lo_cur, z_hi_exp), -1.0, 1.0)
                    if policy_lo_fn is not None
                    else actions[:, :, -1, :].reshape(bsz * n_samples, self.act_dim)
                )
                total_return = total_return + discount * alive * value_lo_fn(z_lo_cur, a_end)

            scores = total_return.view(bsz, n_samples)
            elite_vals, elite_idx = torch.topk(scores, k=n_elites, dim=1)
            elite_actions = torch.gather(
                actions,
                dim=1,
                index=elite_idx[:, :, None, None].expand(
                    bsz, n_elites, self.plan_len, self.act_dim
                ),
            )

            max_val = elite_vals.max(dim=1, keepdim=True).values
            weights = torch.exp(self.temperature * (elite_vals - max_val))
            weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-8)

            w_exp = weights[:, :, None, None]
            mean = (w_exp * elite_actions).sum(dim=1)
            var = (w_exp * (elite_actions - mean.unsqueeze(1)) ** 2).sum(dim=1)
            std = torch.clamp(torch.sqrt(var + 1e-6), self.min_std, self.max_std)

        self._prev_mean = mean.detach()
        if deterministic:
            best_actions = mean[:, 0, :]
        else:
            best_actions = torch.clamp(
                mean[:, 0, :] + std[:, 0, :] * torch.randn_like(mean[:, 0, :]), -1.0, 1.0
            )
        return torch.clamp(best_actions, -1.0, 1.0)
