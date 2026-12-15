"""Neural network architectures: TransferableActor and PrivilegedTwinCritic."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from apex_sim.env.telemetry import ACTOR_STACKED_DIM, CRITIC_OBS_DIM

LOG_STD_MIN = -5.0
LOG_STD_MAX = 2.0


def _build_mlp(in_dim: int, hidden_dims: tuple[int, ...], out_dim: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    cur = in_dim
    for h in hidden_dims:
        layers.append(nn.Linear(cur, h))
        layers.append(nn.LayerNorm(h))
        layers.append(nn.SiLU())
        cur = h
    layers.append(nn.Linear(cur, out_dim))
    return nn.Sequential(*layers)


class TransferableActor(nn.Module):
    """Squashed Gaussian policy operating purely on transferable sensor observations.

    Output action vector (dim=3):
    - action[:, 0]: steering in [-1, 1]
    - action[:, 1]: throttle in [0, 1]
    - action[:, 2]: brake in [0, 1]
    """

    def __init__(
        self,
        actor_obs_dim: int = ACTOR_STACKED_DIM,
        action_dim: int = 3,
        hidden_dims: tuple[int, ...] = (512, 512, 256),
    ) -> None:
        super().__init__()
        self.actor_obs_dim = actor_obs_dim
        self.action_dim = action_dim
        self.net = _build_mlp(actor_obs_dim, hidden_dims, action_dim * 2)

    def forward(self, actor_obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.net(actor_obs)
        mean, log_std = torch.chunk(out, 2, dim=-1)
        log_std = torch.clamp(log_std, LOG_STD_MIN, LOG_STD_MAX)
        return mean, log_std

    @staticmethod
    def _squash(raw: torch.Tensor) -> torch.Tensor:
        t = torch.tanh(raw)
        steer = t[..., 0:1]
        throttle = 0.5 * (t[..., 1:2] + 1.0)
        brake = 0.5 * (t[..., 2:3] + 1.0)
        return torch.cat([steer, throttle, brake], dim=-1)

    def deterministic_action(self, actor_obs: torch.Tensor) -> torch.Tensor:
        """Clean deterministic forward pass (ONNX-exportable)."""
        mean, _ = self.forward(actor_obs)
        return self._squash(mean)

    def sample(self, actor_obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Reparameterized stochastic sample with exact squashing Jacobian log_prob."""
        mean, log_std = self.forward(actor_obs)
        std = torch.exp(log_std)
        noise = torch.randn_like(mean)
        raw = mean + std * noise
        t = torch.tanh(raw)
        action = torch.cat([t[..., 0:1], 0.5 * (t[..., 1:2] + 1.0), 0.5 * (t[..., 2:3] + 1.0)], dim=-1)

        # Gaussian log_prob
        log_prob = -0.5 * (((raw - mean) / (std + 1e-8)) ** 2 + 2.0 * log_std + math.log(2.0 * math.pi))
        # Jacobian correction: d(tanh(u))/du = 1 - tanh^2(u); for 0.5*(tanh+1) scale factor 0.5
        log_det = torch.log(torch.clamp(1.0 - t * t, min=1e-6))
        log_prob = log_prob - log_det
        # Constant log(0.5) terms for throttle & brake
        log_prob = log_prob.sum(dim=-1, keepdim=True) - 2.0 * math.log(0.5)
        return action, log_prob


class PrivilegedTwinCritic(nn.Module):
    """Twin Q-networks consuming full privileged simulator state + vehicle descriptor."""

    def __init__(
        self,
        critic_obs_dim: int = CRITIC_OBS_DIM,
        action_dim: int = 3,
        hidden_dims: tuple[int, ...] = (512, 512, 256),
    ) -> None:
        super().__init__()
        self.q1 = _build_mlp(critic_obs_dim + action_dim, hidden_dims, 1)
        self.q2 = _build_mlp(critic_obs_dim + action_dim, hidden_dims, 1)

    def forward(self, critic_obs: torch.Tensor, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([critic_obs, action], dim=-1)
        return self.q1(x), self.q2(x)
