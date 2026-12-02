"""Off-policy / world-model sequence replay buffer respecting episode boundaries."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch


class SequenceReplayBuffer:
    """
    Circular multi-environment sequence replay buffer stored in host RAM (float32 or float16 NumPy)
    and transferred to target device as float32 only on minibatch sampling.

    Stores `(obs_t, next_obs_t, action_t, reward_t, terminated_t, episode_done_t)` plus lightweight
    diagnostic metadata (`stage`, `source_id`, `in_fov`, `target_dist`, `min_lidar`) per env so
    contiguous horizon-`H` sequences `[H, B, ...]` can be sampled cleanly for:
      - LeWM (JEPA multi-step latent prediction)
      - LeWM + RL (SAC / auxiliary JEPA)
      - LeWM + TD-MPC2 / H-JEPA + TD-MPC2 (single- or multi-timescale latent rollouts)
    """

    def __init__(
        self,
        capacity: int,
        obs_dim: int,
        act_dim: int,
        num_envs: int = 1,
        device: str | torch.device = "cpu",
        obs_dtype: np.dtype | type | str = np.float32,
    ) -> None:
        self.capacity_per_env = max(16, int(capacity) // max(1, int(num_envs)))
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.obs_dtype = np.dtype(obs_dtype)

        shape = (self.capacity_per_env, self.num_envs)
        self.obs = np.zeros((*shape, self.obs_dim), dtype=self.obs_dtype)
        self.next_obs = np.zeros((*shape, self.obs_dim), dtype=self.obs_dtype)
        self.actions = np.zeros((*shape, self.act_dim), dtype=np.float32)
        self.rewards = np.zeros(shape, dtype=np.float32)
        self.terminateds = np.zeros(shape, dtype=np.float32)
        self.episode_dones = np.zeros(shape, dtype=np.float32)
        self.stages = np.ones(shape, dtype=np.int32)
        self.source_ids = np.zeros(shape, dtype=np.int8)
        self.in_fov = np.zeros(shape, dtype=np.uint8)
        self.target_dist = np.zeros(shape, dtype=np.float16)
        self.min_lidar = np.full(shape, 3.0, dtype=np.float16)

        self.ptr = 0
        self.size_per_env = 0
        self._stage_index_cache_key: tuple[int, int, int] | None = None
        self._stage_index_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def __len__(self) -> int:
        return self.size_per_env * self.num_envs

    def add(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: np.ndarray | float,
        next_obs: np.ndarray,
        terminated: np.ndarray | bool,
        episode_done: np.ndarray | bool,
        stage: np.ndarray | int = 1,
        source_id: np.ndarray | int = 0,
        in_fov: np.ndarray | int | bool = 0,
        target_dist: np.ndarray | float = 0.0,
        min_lidar: np.ndarray | float = 3.0,
    ) -> None:
        """Append one vectorized step `[num_envs, ...]` into the circular buffer."""
        obs_arr = np.asarray(obs, dtype=self.obs_dtype).reshape(self.num_envs, self.obs_dim)
        next_obs_arr = np.asarray(next_obs, dtype=self.obs_dtype).reshape(
            self.num_envs, self.obs_dim
        )
        act_arr = np.asarray(action, dtype=np.float32).reshape(self.num_envs, self.act_dim)
        rew_arr = np.broadcast_to(np.asarray(reward, dtype=np.float32), (self.num_envs,))
        term_arr = np.broadcast_to(np.asarray(terminated, dtype=np.float32), (self.num_envs,))
        ep_done_arr = np.broadcast_to(np.asarray(episode_done, dtype=np.float32), (self.num_envs,))
        stage_arr = np.broadcast_to(np.asarray(stage, dtype=np.int32), (self.num_envs,))
        source_arr = np.broadcast_to(np.asarray(source_id, dtype=np.int8), (self.num_envs,))
        fov_arr = np.broadcast_to(np.asarray(in_fov, dtype=np.uint8), (self.num_envs,))
        dist_arr = np.broadcast_to(np.asarray(target_dist, dtype=np.float16), (self.num_envs,))
        lidar_arr = np.broadcast_to(np.asarray(min_lidar, dtype=np.float16), (self.num_envs,))

        self.obs[self.ptr] = obs_arr
        self.next_obs[self.ptr] = next_obs_arr
        self.actions[self.ptr] = act_arr
        self.rewards[self.ptr] = rew_arr
        self.terminateds[self.ptr] = term_arr
        self.episode_dones[self.ptr] = ep_done_arr
        self.stages[self.ptr] = stage_arr
        self.source_ids[self.ptr] = source_arr
        self.in_fov[self.ptr] = fov_arr
        self.target_dist[self.ptr] = dist_arr
        self.min_lidar[self.ptr] = lidar_arr

        self.ptr = (self.ptr + 1) % self.capacity_per_env
        self.size_per_env = min(self.capacity_per_env, self.size_per_env + 1)
        self._stage_index_cache_key = None

    def can_sample(self, horizon: int) -> bool:
        return self.size_per_env > horizon + 1

    def _valid_start_indices(self, horizon: int) -> np.ndarray:
        if self.size_per_env < self.capacity_per_env:
            # Buffer has not wrapped yet: valid starts are [0, size_per_env - horizon]
            return np.arange(0, self.size_per_env - horizon + 1, dtype=np.int64)
        # Wrapped circularly: oldest element is at self.ptr; exclude windows crossing self.ptr - 1 -> self.ptr
        return (self.ptr + np.arange(self.capacity_per_env - horizon + 1, dtype=np.int64)) % (
            self.capacity_per_env
        )

    def _get_stage_index_map(self, horizon: int) -> dict[int, tuple[np.ndarray, np.ndarray]]:
        key = (self.ptr, self.size_per_env, int(horizon))
        if self._stage_index_cache_key == key:
            return self._stage_index_cache

        valid_starts = self._valid_start_indices(horizon)
        stages_grid = self.stages[valid_starts]  # [N_valid, E]
        stage_map: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for stg in np.unique(stages_grid):
            local_t, local_e = np.nonzero(stages_grid == stg)
            if len(local_t) > 0:
                stage_map[int(stg)] = (valid_starts[local_t], local_e.astype(np.int64))

        self._stage_index_cache_key = key
        self._stage_index_cache = stage_map
        return stage_map

    def sample_sequences(
        self,
        batch_size: int,
        horizon: int,
        rng: np.random.Generator | None = None,
        stage_balanced: bool = False,
    ) -> dict[str, torch.Tensor]:
        """
        Sample `batch_size` contiguous horizon-`horizon` chunks without crossing the write cursor.

        Returns dict of float32 device tensors:
          - `obs`:          [H, B, obs_dim]
          - `next_obs`:     [H, B, obs_dim]
          - `actions`:      [H, B, act_dim]
          - `rewards`:      [H, B]
          - `terminateds`:  [H, B]
          - `episode_dones`:[H, B]
          - `valid_mask`:   [H, B] (1.0 up to and including the step where episode_done=1, 0.0 after)
        """
        if not self.can_sample(horizon):
            raise ValueError(
                f"Not enough steps in replay ({self.size_per_env} per env) for horizon={horizon}."
            )
        gen = rng if rng is not None else np.random.default_rng()

        if stage_balanced:
            stage_map = self._get_stage_index_map(horizon)
            stages_present = sorted(stage_map.keys())
            chosen_stages = gen.choice(stages_present, size=batch_size, replace=True)
            start_t = np.empty(batch_size, dtype=np.int64)
            env_idx = np.empty(batch_size, dtype=np.int64)
            for stg in stages_present:
                pos = np.flatnonzero(chosen_stages == stg)
                if len(pos) == 0:
                    continue
                t_pool, e_pool = stage_map[stg]
                pick = gen.integers(0, len(t_pool), size=len(pos))
                start_t[pos] = t_pool[pick]
                env_idx[pos] = e_pool[pick]
        else:
            valid_starts = self._valid_start_indices(horizon)
            start_t = gen.choice(valid_starts, size=batch_size, replace=True)
            env_idx = gen.integers(0, self.num_envs, size=batch_size)

        offsets = np.arange(horizon, dtype=np.int64)[:, None]  # [H, 1]
        t_idx = (start_t[None, :] + offsets) % self.capacity_per_env  # [H, B]
        e_idx = np.broadcast_to(env_idx[None, :], (horizon, batch_size))

        obs_seq = np.asarray(self.obs[t_idx, e_idx], dtype=np.float32)
        next_obs_seq = np.asarray(self.next_obs[t_idx, e_idx], dtype=np.float32)
        act_seq = self.actions[t_idx, e_idx]
        rew_seq = self.rewards[t_idx, e_idx]
        term_seq = self.terminateds[t_idx, e_idx]
        ep_done_seq = self.episode_dones[t_idx, e_idx]

        # Build mask so steps strictly after an episode_done inside the chunk are zero-weighted
        valid_mask = np.ones((horizon, batch_size), dtype=np.float32)
        for t in range(1, horizon):
            valid_mask[t] = valid_mask[t - 1] * (1.0 - ep_done_seq[t - 1])

        return {
            "obs": torch.as_tensor(obs_seq, dtype=torch.float32, device=self.device),
            "next_obs": torch.as_tensor(next_obs_seq, dtype=torch.float32, device=self.device),
            "actions": torch.as_tensor(act_seq, dtype=torch.float32, device=self.device),
            "rewards": torch.as_tensor(rew_seq, dtype=torch.float32, device=self.device),
            "terminateds": torch.as_tensor(term_seq, dtype=torch.float32, device=self.device),
            "episode_dones": torch.as_tensor(ep_done_seq, dtype=torch.float32, device=self.device),
            "valid_mask": torch.as_tensor(valid_mask, dtype=torch.float32, device=self.device),
        }

    def _ordered_time_indices(self) -> np.ndarray:
        if self.size_per_env < self.capacity_per_env:
            return np.arange(self.size_per_env, dtype=np.int64)
        return (self.ptr + np.arange(self.capacity_per_env, dtype=np.int64)) % self.capacity_per_env

    def save(self, path: str | Path) -> Path:
        """Persist populated replay buffer slices to disk as a single `.npz` file."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        order = self._ordered_time_indices()
        np.savez_compressed(
            out,
            obs=self.obs[order],
            next_obs=self.next_obs[order],
            actions=self.actions[order],
            rewards=self.rewards[order],
            terminateds=self.terminateds[order],
            episode_dones=self.episode_dones[order],
            stages=self.stages[order],
            source_ids=self.source_ids[order],
            in_fov=self.in_fov[order],
            target_dist=self.target_dist[order],
            min_lidar=self.min_lidar[order],
        )
        return out

    def save_sharded(
        self,
        dir_path: str | Path,
        shard_size: int = 70_000,
        obs_dtype: np.dtype | type | str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Path:
        """
        Save replay buffer as a sharded dataset directory with `manifest.json` and
        losslessly deduplicated `next_obs` (stores only episode-boundary / differing next_obs).
        """
        out_dir = Path(dir_path)
        out_dir.mkdir(parents=True, exist_ok=True)
        save_dtype = np.dtype(obs_dtype) if obs_dtype is not None else self.obs_dtype

        order = self._ordered_time_indices()
        total_t = len(order)
        steps_per_shard = max(1, int(shard_size) // max(1, self.num_envs))

        shard_entries: list[dict[str, Any]] = []
        shard_idx = 0
        for start in range(0, total_t, steps_per_shard):
            end = min(total_t, start + steps_per_shard)
            idx_slice = order[start:end]
            s_len = len(idx_slice)

            s_obs = np.asarray(self.obs[idx_slice], dtype=save_dtype)
            s_next_obs = np.asarray(self.next_obs[idx_slice], dtype=save_dtype)
            s_ep_dones = self.episode_dones[idx_slice]

            # Lossless deduplication: store next_obs only on episode boundaries, last step, or diffs
            need_store = np.zeros((s_len, self.num_envs), dtype=bool)
            need_store[-1, :] = True
            need_store |= s_ep_dones > 0.5
            if s_len > 1:
                need_store[:-1] |= np.any(s_next_obs[:-1] != s_obs[1:], axis=-1)

            sp_t, sp_e = np.nonzero(need_store)
            sp_next_obs = s_next_obs[sp_t, sp_e]

            shard_name = f"shard_{shard_idx:03d}.npz"
            shard_path = out_dir / shard_name
            np.savez_compressed(
                shard_path,
                obs=s_obs,
                special_t=sp_t.astype(np.int32),
                special_e=sp_e.astype(np.int16),
                special_next_obs=sp_next_obs,
                actions=self.actions[idx_slice],
                rewards=self.rewards[idx_slice],
                terminateds=self.terminateds[idx_slice],
                episode_dones=s_ep_dones,
                stages=self.stages[idx_slice].astype(np.int8),
                source_ids=self.source_ids[idx_slice],
                in_fov=self.in_fov[idx_slice],
                target_dist=self.target_dist[idx_slice],
                min_lidar=self.min_lidar[idx_slice],
            )
            shard_entries.append(
                {
                    "file": shard_name,
                    "steps_per_env": int(s_len),
                    "transitions": int(s_len * self.num_envs),
                    "special_next_obs_count": int(len(sp_t)),
                    "size_bytes": int(shard_path.stat().st_size),
                }
            )
            shard_idx += 1

        manifest: dict[str, Any] = {
            "format": "ackbot_sharded_replay_v1",
            "num_envs": self.num_envs,
            "obs_dim": self.obs_dim,
            "act_dim": self.act_dim,
            "obs_dtype": str(save_dtype),
            "steps_per_env": int(total_t),
            "total_transitions": int(total_t * self.num_envs),
            "shards": shard_entries,
        }
        if metadata:
            manifest["metadata"] = metadata

        with open(out_dir / "manifest.json", "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

        return out_dir

    @classmethod
    def load(
        cls,
        path: str | Path,
        device: str | torch.device = "cpu",
        obs_dtype: np.dtype | type | str | None = None,
    ) -> "SequenceReplayBuffer":
        """Load a saved `.npz` file or sharded dataset directory into a SequenceReplayBuffer."""
        src = Path(path)
        if src.is_dir() or (src / "manifest.json").exists():
            return cls._load_sharded(src, device=device, obs_dtype=obs_dtype)

        data = np.load(src)
        obs = data["obs"]
        t_len, num_envs, obs_dim = obs.shape
        act_dim = data["actions"].shape[-1]
        resolved_dtype = np.dtype(obs_dtype) if obs_dtype is not None else obs.dtype
        buf = cls(
            capacity=max(16, t_len) * num_envs,
            obs_dim=obs_dim,
            act_dim=act_dim,
            num_envs=num_envs,
            device=device,
            obs_dtype=resolved_dtype,
        )
        buf.obs[:t_len] = obs.astype(resolved_dtype, copy=False)
        buf.next_obs[:t_len] = data["next_obs"].astype(resolved_dtype, copy=False)
        buf.actions[:t_len] = data["actions"]
        buf.rewards[:t_len] = data["rewards"]
        buf.terminateds[:t_len] = data["terminateds"]
        buf.episode_dones[:t_len] = data["episode_dones"]
        buf.stages[:t_len] = data["stages"]
        if "source_ids" in data:
            buf.source_ids[:t_len] = data["source_ids"]
        if "in_fov" in data:
            buf.in_fov[:t_len] = data["in_fov"]
        if "target_dist" in data:
            buf.target_dist[:t_len] = data["target_dist"]
        if "min_lidar" in data:
            buf.min_lidar[:t_len] = data["min_lidar"]
        buf.size_per_env = t_len
        buf.ptr = t_len % buf.capacity_per_env
        return buf

    @classmethod
    def _load_sharded(
        cls,
        dir_path: Path,
        device: str | torch.device = "cpu",
        obs_dtype: np.dtype | type | str | None = None,
    ) -> "SequenceReplayBuffer":
        manifest_path = dir_path / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Sharded dataset manifest not found: {manifest_path}")
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        total_t = int(manifest["steps_per_env"])
        num_envs = int(manifest["num_envs"])
        obs_dim = int(manifest["obs_dim"])
        act_dim = int(manifest["act_dim"])
        resolved_dtype = np.dtype(obs_dtype) if obs_dtype is not None else np.dtype(manifest["obs_dtype"])

        buf = cls(
            capacity=max(16, total_t) * num_envs,
            obs_dim=obs_dim,
            act_dim=act_dim,
            num_envs=num_envs,
            device=device,
            obs_dtype=resolved_dtype,
        )

        cursor = 0
        for shard_info in manifest["shards"]:
            data = np.load(dir_path / shard_info["file"])
            s_obs = data["obs"].astype(resolved_dtype, copy=False)
            s_len = s_obs.shape[0]
            end = cursor + s_len

            buf.obs[cursor:end] = s_obs
            if s_len > 1:
                buf.next_obs[cursor : end - 1] = s_obs[1:]
            sp_t = data["special_t"].astype(np.int64)
            sp_e = data["special_e"].astype(np.int64)
            if len(sp_t) > 0:
                sp_next = data["special_next_obs"].astype(resolved_dtype, copy=False)
                buf.next_obs[cursor + sp_t, sp_e] = sp_next

            buf.actions[cursor:end] = data["actions"]
            buf.rewards[cursor:end] = data["rewards"]
            buf.terminateds[cursor:end] = data["terminateds"]
            buf.episode_dones[cursor:end] = data["episode_dones"]
            buf.stages[cursor:end] = data["stages"].astype(np.int32)
            if "source_ids" in data:
                buf.source_ids[cursor:end] = data["source_ids"]
            if "in_fov" in data:
                buf.in_fov[cursor:end] = data["in_fov"]
            if "target_dist" in data:
                buf.target_dist[cursor:end] = data["target_dist"]
            if "min_lidar" in data:
                buf.min_lidar[cursor:end] = data["min_lidar"]
            cursor = end

        buf.size_per_env = cursor
        buf.ptr = cursor % buf.capacity_per_env
        return buf


class MixedReplaySampler:
    """
    Offline-to-online replay sampler mixing sequences from a static offline dataset and a
    growing online replay buffer (RLPD / TD-MPC2 style 50/50 batch mixing).
    """

    def __init__(
        self,
        offline_replay: SequenceReplayBuffer,
        online_replay: SequenceReplayBuffer | None = None,
        offline_ratio: float = 0.5,
        stage_balanced_offline: bool = False,
    ) -> None:
        self.offline_replay = offline_replay
        self.online_replay = online_replay
        self.offline_ratio = float(np.clip(offline_ratio, 0.0, 1.0))
        self.stage_balanced_offline = bool(stage_balanced_offline)

    def can_sample(self, horizon: int) -> bool:
        off_ok = self.offline_replay.can_sample(horizon)
        on_ok = self.online_replay is not None and self.online_replay.can_sample(horizon)
        return off_ok or on_ok

    def sample_sequences(
        self,
        batch_size: int,
        horizon: int,
        rng: np.random.Generator | None = None,
        stage_balanced: bool = False,
    ) -> dict[str, torch.Tensor]:
        off_ok = self.offline_replay.can_sample(horizon)
        on_ok = self.online_replay is not None and self.online_replay.can_sample(horizon)

        if off_ok and not on_ok:
            return self.offline_replay.sample_sequences(
                batch_size=batch_size,
                horizon=horizon,
                rng=rng,
                stage_balanced=(stage_balanced or self.stage_balanced_offline),
            )
        if on_ok and not off_ok:
            assert self.online_replay is not None
            return self.online_replay.sample_sequences(
                batch_size=batch_size,
                horizon=horizon,
                rng=rng,
                stage_balanced=stage_balanced,
            )

        assert self.online_replay is not None
        n_off = max(1, min(batch_size - 1, int(round(batch_size * self.offline_ratio))))
        if self.offline_ratio <= 0.0:
            return self.online_replay.sample_sequences(
                batch_size=batch_size, horizon=horizon, rng=rng, stage_balanced=stage_balanced
            )
        if self.offline_ratio >= 1.0:
            return self.offline_replay.sample_sequences(
                batch_size=batch_size,
                horizon=horizon,
                rng=rng,
                stage_balanced=(stage_balanced or self.stage_balanced_offline),
            )
        n_on = batch_size - n_off

        b_off = self.offline_replay.sample_sequences(
            batch_size=n_off,
            horizon=horizon,
            rng=rng,
            stage_balanced=(stage_balanced or self.stage_balanced_offline),
        )
        b_on = self.online_replay.sample_sequences(
            batch_size=n_on,
            horizon=horizon,
            rng=rng,
            stage_balanced=stage_balanced,
        )
        return {k: torch.cat([b_off[k], b_on[k]], dim=1) for k in b_off}
