"""Asymmetric replay buffer and human-demonstration (.npz) expert buffer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from apex_sim.env.telemetry import ACTOR_STACKED_DIM, CRITIC_OBS_DIM


class AsymmetricReplayBuffer:
    """CPU-backed ring buffer storing asymmetric (actor_obs, critic_obs) transitions."""

    def __init__(
        self,
        capacity: int = 300_000,
        actor_obs_dim: int = ACTOR_STACKED_DIM,
        critic_obs_dim: int = CRITIC_OBS_DIM,
        action_dim: int = 3,
        device: str | torch.device = "cpu",
    ) -> None:
        self.capacity = int(capacity)
        self.device = torch.device(device)
        self.ptr = 0
        self.size = 0

        self.actor_obs = torch.zeros((self.capacity, actor_obs_dim), dtype=torch.float32)
        self.critic_obs = torch.zeros((self.capacity, critic_obs_dim), dtype=torch.float32)
        self.actions = torch.zeros((self.capacity, action_dim), dtype=torch.float32)
        self.rewards = torch.zeros((self.capacity, 1), dtype=torch.float32)
        self.next_actor_obs = torch.zeros((self.capacity, actor_obs_dim), dtype=torch.float32)
        self.next_critic_obs = torch.zeros((self.capacity, critic_obs_dim), dtype=torch.float32)
        self.dones = torch.zeros((self.capacity, 1), dtype=torch.float32)

    def __len__(self) -> int:
        return self.size

    def add_batch(
        self,
        actor_obs: torch.Tensor | np.ndarray,
        critic_obs: torch.Tensor | np.ndarray,
        actions: torch.Tensor | np.ndarray,
        rewards: torch.Tensor | np.ndarray,
        next_actor_obs: torch.Tensor | np.ndarray,
        next_critic_obs: torch.Tensor | np.ndarray,
        dones: torch.Tensor | np.ndarray,
    ) -> None:
        a = torch.as_tensor(actor_obs, dtype=torch.float32).detach().cpu()
        c = torch.as_tensor(critic_obs, dtype=torch.float32).detach().cpu()
        act = torch.as_tensor(actions, dtype=torch.float32).detach().cpu()
        rew = torch.as_tensor(rewards, dtype=torch.float32).detach().cpu().reshape(-1, 1)
        na = torch.as_tensor(next_actor_obs, dtype=torch.float32).detach().cpu()
        nc = torch.as_tensor(next_critic_obs, dtype=torch.float32).detach().cpu()
        dn = torch.as_tensor(dones, dtype=torch.float32).detach().cpu().reshape(-1, 1)

        n = a.shape[0]
        if n >= self.capacity:
            a, c, act, rew, na, nc, dn = (
                a[-self.capacity :],
                c[-self.capacity :],
                act[-self.capacity :],
                rew[-self.capacity :],
                na[-self.capacity :],
                nc[-self.capacity :],
                dn[-self.capacity :],
            )
            n = self.capacity

        end = self.ptr + n
        if end <= self.capacity:
            sl = slice(self.ptr, end)
            self.actor_obs[sl] = a
            self.critic_obs[sl] = c
            self.actions[sl] = act
            self.rewards[sl] = rew
            self.next_actor_obs[sl] = na
            self.next_critic_obs[sl] = nc
            self.dones[sl] = dn
        else:
            first = self.capacity - self.ptr
            rest = n - first
            self.actor_obs[self.ptr :] = a[:first]
            self.critic_obs[self.ptr :] = c[:first]
            self.actions[self.ptr :] = act[:first]
            self.rewards[self.ptr :] = rew[:first]
            self.next_actor_obs[self.ptr :] = na[:first]
            self.next_critic_obs[self.ptr :] = nc[:first]
            self.dones[self.ptr :] = dn[:first]

            self.actor_obs[:rest] = a[first:]
            self.critic_obs[:rest] = c[first:]
            self.actions[:rest] = act[first:]
            self.rewards[:rest] = rew[first:]
            self.next_actor_obs[:rest] = na[first:]
            self.next_critic_obs[:rest] = nc[first:]
            self.dones[:rest] = dn[first:]

        self.ptr = (self.ptr + n) % self.capacity
        self.size = min(self.capacity, self.size + n)

    def sample(self, batch_size: int) -> dict[str, torch.Tensor]:
        idx = torch.randint(0, self.size, (batch_size,))
        return {
            "actor_obs": self.actor_obs[idx].to(self.device),
            "critic_obs": self.critic_obs[idx].to(self.device),
            "actions": self.actions[idx].to(self.device),
            "rewards": self.rewards[idx].to(self.device),
            "next_actor_obs": self.next_actor_obs[idx].to(self.device),
            "next_critic_obs": self.next_critic_obs[idx].to(self.device),
            "dones": self.dones[idx].to(self.device),
        }


class ExpertDemoBuffer:
    """Stores and loads human driving / live DAgger takeover transitions from .npz files."""

    def __init__(self, device: str | torch.device = "cpu") -> None:
        self.device = torch.device(device)
        self._chunks: list[dict[str, np.ndarray]] = []
        self.actor_obs: torch.Tensor | None = None
        self.critic_obs: torch.Tensor | None = None
        self.actions: torch.Tensor | None = None
        self.rewards: torch.Tensor | None = None
        self.next_actor_obs: torch.Tensor | None = None
        self.next_critic_obs: torch.Tensor | None = None
        self.dones: torch.Tensor | None = None
        self.size = 0

    def __len__(self) -> int:
        return self.size

    @staticmethod
    def save_episode_npz(
        path: str | Path,
        actor_obs: np.ndarray,
        critic_obs: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        next_actor_obs: np.ndarray,
        next_critic_obs: np.ndarray,
        dones: np.ndarray,
        metadata: dict[str, Any] | None = None,
    ) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out,
            actor_obs=np.asarray(actor_obs, dtype=np.float32),
            critic_obs=np.asarray(critic_obs, dtype=np.float32),
            actions=np.asarray(actions, dtype=np.float32),
            rewards=np.asarray(rewards, dtype=np.float32).reshape(-1, 1),
            next_actor_obs=np.asarray(next_actor_obs, dtype=np.float32),
            next_critic_obs=np.asarray(next_critic_obs, dtype=np.float32),
            dones=np.asarray(dones, dtype=np.float32).reshape(-1, 1),
            metadata=json.dumps(metadata or {}),
        )
        return out

    def add_arrays(
        self,
        actor_obs: np.ndarray,
        critic_obs: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        next_actor_obs: np.ndarray,
        next_critic_obs: np.ndarray,
        dones: np.ndarray,
    ) -> None:
        if len(actor_obs) == 0:
            return
        self._chunks.append(
            {
                "actor_obs": np.asarray(actor_obs, dtype=np.float32),
                "critic_obs": np.asarray(critic_obs, dtype=np.float32),
                "actions": np.asarray(actions, dtype=np.float32),
                "rewards": np.asarray(rewards, dtype=np.float32).reshape(-1, 1),
                "next_actor_obs": np.asarray(next_actor_obs, dtype=np.float32),
                "next_critic_obs": np.asarray(next_critic_obs, dtype=np.float32),
                "dones": np.asarray(dones, dtype=np.float32).reshape(-1, 1),
            }
        )
        self._rebuild()

    def _rebuild(self) -> None:
        if not self._chunks:
            self.size = 0
            return
        self.actor_obs = torch.from_numpy(np.concatenate([c["actor_obs"] for c in self._chunks], axis=0))
        self.critic_obs = torch.from_numpy(np.concatenate([c["critic_obs"] for c in self._chunks], axis=0))
        self.actions = torch.from_numpy(np.concatenate([c["actions"] for c in self._chunks], axis=0))
        self.rewards = torch.from_numpy(np.concatenate([c["rewards"] for c in self._chunks], axis=0))
        self.next_actor_obs = torch.from_numpy(np.concatenate([c["next_actor_obs"] for c in self._chunks], axis=0))
        self.next_critic_obs = torch.from_numpy(np.concatenate([c["next_critic_obs"] for c in self._chunks], axis=0))
        self.dones = torch.from_numpy(np.concatenate([c["dones"] for c in self._chunks], axis=0))
        self.size = int(self.actor_obs.shape[0])

    def load_dir(self, demos_dir: str | Path) -> int:
        root = Path(demos_dir)
        if not root.exists():
            return 0
        self._chunks.clear()
        files = sorted(root.rglob("*.npz"))
        for f in files:
            with np.load(f, allow_pickle=False) as d:
                self._chunks.append(
                    {
                        "actor_obs": d["actor_obs"].astype(np.float32),
                        "critic_obs": d["critic_obs"].astype(np.float32),
                        "actions": d["actions"].astype(np.float32),
                        "rewards": d["rewards"].astype(np.float32).reshape(-1, 1),
                        "next_actor_obs": d["next_actor_obs"].astype(np.float32),
                        "next_critic_obs": d["next_critic_obs"].astype(np.float32),
                        "dones": d["dones"].astype(np.float32).reshape(-1, 1),
                    }
                )
        self._rebuild()
        return len(files)

    def sample(self, batch_size: int) -> dict[str, torch.Tensor]:
        assert self.size > 0 and self.actor_obs is not None
        idx = torch.randint(0, self.size, (batch_size,))
        return {
            "actor_obs": self.actor_obs[idx].to(self.device),
            "critic_obs": self.critic_obs[idx].to(self.device),
            "actions": self.actions[idx].to(self.device),
            "rewards": self.rewards[idx].to(self.device),
            "next_actor_obs": self.next_actor_obs[idx].to(self.device),
            "next_critic_obs": self.next_critic_obs[idx].to(self.device),
            "dones": self.dones[idx].to(self.device),
        }
