"""Asymmetric Soft Actor-Critic (SAC) trainer with BC warm-start, RLPD expert mixing, and checkpointing."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from apex_sim.env.telemetry import ACTOR_STACKED_DIM, CRITIC_OBS_DIM
from apex_sim.rl.networks import PrivilegedTwinCritic, TransferableActor
from apex_sim.rl.replay_buffer import AsymmetricReplayBuffer, ExpertDemoBuffer


class AsymmetricSACTrainer:
    """Trains a transferable Actor using a privileged Twin-Q Critic."""

    def __init__(
        self,
        actor_obs_dim: int = ACTOR_STACKED_DIM,
        critic_obs_dim: int = CRITIC_OBS_DIM,
        action_dim: int = 3,
        device: str | torch.device = "cpu",
        lr: float = 3e-4,
        gamma: float = 0.99,
        tau: float = 0.005,
        init_alpha: float = 0.2,
    ) -> None:
        self.device = torch.device(device)
        self.actor_obs_dim = actor_obs_dim
        self.critic_obs_dim = critic_obs_dim
        self.action_dim = action_dim
        self.gamma = float(gamma)
        self.tau = float(tau)

        self.actor = TransferableActor(actor_obs_dim, action_dim).to(self.device)
        self.critic = PrivilegedTwinCritic(critic_obs_dim, action_dim).to(self.device)
        self.critic_target = copy.deepcopy(self.critic).to(self.device)
        for p in self.critic_target.parameters():
            p.requires_grad = False

        self.actor_opt = torch.optim.AdamW(self.actor.parameters(), lr=lr, weight_decay=1e-5)
        self.critic_opt = torch.optim.AdamW(self.critic.parameters(), lr=lr, weight_decay=1e-5)

        self.target_entropy = -float(action_dim)
        self.log_alpha = torch.tensor([float(np.log(init_alpha))], dtype=torch.float32, device=self.device, requires_grad=True)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=lr)
        self.total_updates = 0

    @property
    def alpha(self) -> torch.Tensor:
        return torch.exp(self.log_alpha)

    @torch.no_grad()
    def select_action(
        self, actor_obs: np.ndarray | torch.Tensor, deterministic: bool = False
    ) -> np.ndarray | torch.Tensor:
        is_np = isinstance(actor_obs, np.ndarray)
        obs_t = torch.as_tensor(actor_obs, dtype=torch.float32, device=self.device)
        single = obs_t.ndim == 1
        if single:
            obs_t = obs_t.unsqueeze(0)
        if deterministic:
            act = self.actor.deterministic_action(obs_t)
        else:
            act, _ = self.actor.sample(obs_t)
        if single:
            act = act.squeeze(0)
        return act.detach().cpu().numpy() if is_np else act

    def _sample_mixed(
        self,
        replay_buffer: AsymmetricReplayBuffer,
        expert_buffer: ExpertDemoBuffer | None,
        expert_ratio: float,
        batch_size: int,
    ) -> dict[str, torch.Tensor]:
        if expert_buffer is None or len(expert_buffer) == 0 or expert_ratio <= 0.0:
            return replay_buffer.sample(batch_size)
        n_exp = max(1, min(batch_size - 1, int(round(batch_size * expert_ratio))))
        n_rl = batch_size - n_exp
        b_rl = replay_buffer.sample(n_rl)
        b_exp = expert_buffer.sample(n_exp)
        return {k: torch.cat([b_rl[k], b_exp[k]], dim=0) for k in b_rl}

    def update(
        self,
        replay_buffer: AsymmetricReplayBuffer,
        expert_buffer: ExpertDemoBuffer | None = None,
        expert_ratio: float = 0.0,
        batch_size: int = 256,
    ) -> dict[str, float]:
        batch = self._sample_mixed(replay_buffer, expert_buffer, expert_ratio, batch_size)
        a_obs = batch["actor_obs"]
        c_obs = batch["critic_obs"]
        act = batch["actions"]
        rew = batch["rewards"]
        na_obs = batch["next_actor_obs"]
        nc_obs = batch["next_critic_obs"]
        done = batch["dones"]

        alpha_val = self.alpha.detach()

        # 1. Critic update
        with torch.no_grad():
            next_act, next_logp = self.actor.sample(na_obs)
            tq1, tq2 = self.critic_target(nc_obs, next_act)
            target_v = torch.minimum(tq1, tq2) - alpha_val * next_logp
            target_q = rew + (1.0 - done) * self.gamma * target_v

        q1, q2 = self.critic(c_obs, act)
        critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)

        self.critic_opt.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 5.0)
        self.critic_opt.step()

        # 2. Actor update
        pi_act, logp = self.actor.sample(a_obs)
        pq1, pq2 = self.critic(c_obs, pi_act)
        min_q = torch.minimum(pq1, pq2)
        actor_loss = (alpha_val * logp - min_q).mean()

        self.actor_opt.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 5.0)
        self.actor_opt.step()

        # 3. Entropy temperature update
        alpha_loss = -(self.log_alpha * (logp + self.target_entropy).detach()).mean()
        self.alpha_opt.zero_grad()
        alpha_loss.backward()
        self.alpha_opt.step()

        # 4. Soft target update
        with torch.no_grad():
            for p, pt in zip(self.critic.parameters(), self.critic_target.parameters()):
                pt.data.mul_(1.0 - self.tau).add_(self.tau * p.data)

        self.total_updates += 1
        return {
            "critic_loss": float(critic_loss.item()),
            "actor_loss": float(actor_loss.item()),
            "alpha": float(self.alpha.item()),
            "q_mean": float(min_q.mean().item()),
        }

    def pretrain_bc(
        self,
        expert_buffer: ExpertDemoBuffer,
        epochs: int = 20,
        batch_size: int = 128,
    ) -> dict[str, float]:
        """Behavioral Cloning warm-start of TransferableActor on human demos."""
        if len(expert_buffer) == 0:
            return {"bc_loss_start": 0.0, "bc_loss_end": 0.0}
        steps_per_epoch = max(1, len(expert_buffer) // batch_size)
        bc_start = None
        bc_end = 0.0
        for _ in range(epochs):
            epoch_loss = 0.0
            for _ in range(steps_per_epoch):
                b = expert_buffer.sample(min(batch_size, len(expert_buffer)))
                pred = self.actor.deterministic_action(b["actor_obs"])
                loss = F.mse_loss(pred, b["actions"])
                self.actor_opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 5.0)
                self.actor_opt.step()
                epoch_loss += float(loss.item())
            avg_l = epoch_loss / steps_per_epoch
            if bc_start is None:
                bc_start = avg_l
            bc_end = avg_l
        return {"bc_loss_start": float(bc_start or 0.0), "bc_loss_end": float(bc_end)}

    def save_checkpoint(self, path: str | Path, extra_meta: dict[str, Any] | None = None) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "actor": self.actor.state_dict(),
                "critic": self.critic.state_dict(),
                "critic_target": self.critic_target.state_dict(),
                "log_alpha": self.log_alpha.detach().cpu(),
                "actor_opt": self.actor_opt.state_dict(),
                "critic_opt": self.critic_opt.state_dict(),
                "alpha_opt": self.alpha_opt.state_dict(),
                "total_updates": self.total_updates,
                "extra_meta": extra_meta or {},
            },
            out,
        )
        return out

    def load_checkpoint(self, path: str | Path) -> dict[str, Any]:
        ckpt = torch.load(Path(path), map_location=self.device, weights_only=False)
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        self.critic_target.load_state_dict(ckpt["critic_target"])
        with torch.no_grad():
            self.log_alpha.copy_(ckpt["log_alpha"].to(self.device))
        self.actor_opt.load_state_dict(ckpt["actor_opt"])
        self.critic_opt.load_state_dict(ckpt["critic_opt"])
        self.alpha_opt.load_state_dict(ckpt["alpha_opt"])
        self.total_updates = int(ckpt.get("total_updates", 0))
        return ckpt.get("extra_meta", {})
