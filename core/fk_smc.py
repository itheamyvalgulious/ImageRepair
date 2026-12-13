"""Architecture-Agnostic Feynman-Kac Steering (FK-SMC) Engine.

Works identically across:
  1. Diffusion (DAPS + FK-SMC)
  2. Flow Matching (Flow-SDE + FK-SMC)
  3. Non-Diffusion Masked Autoregressive (MAR + FK-SMC)

Uses systematic resampling with Boltzmann potential weights exp(temperature * (R_t - R_{t-1}))
and Effective Sample Size (ESS) gating to avoid premature particle collapse.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import torch


def systematic_resample(weights: torch.Tensor) -> torch.Tensor:
    """Low-variance systematic resampling for normalized particle weights [K]."""
    K = weights.shape[0]
    cdf = torch.cumsum(weights, dim=0)
    cdf[-1] = 1.0
    u0 = torch.rand(1, device=weights.device, dtype=weights.dtype) / K
    positions = u0 + torch.arange(K, device=weights.device, dtype=weights.dtype) / K
    indices = torch.searchsorted(cdf, positions).clamp(0, K - 1)
    return indices


@dataclass
class FKSMCState:
    prev_rewards: Optional[torch.Tensor] = None
    ess_history: Optional[List[float]] = None
    reward_history: Optional[List[float]] = None

    def __post_init__(self):
        if self.ess_history is None:
            self.ess_history = []
        if self.reward_history is None:
            self.reward_history = []


class FeynmanKacSteerer:
    """Interacting Particle System (SMC) steerer with difference-potential resampling."""

    def __init__(
        self,
        reward_fn: Callable[[torch.Tensor], torch.Tensor],
        temperature: float = 2.0,
        ess_threshold_ratio: float = 0.75,
        potential_type: str = "diff",  # "diff" (incremental) or "max" (absolute)
    ):
        self.reward_fn = reward_fn
        self.temperature = temperature
        self.ess_threshold_ratio = ess_threshold_ratio
        self.potential_type = potential_type

    @torch.no_grad()
    def maybe_resample(
        self,
        particles: torch.Tensor,
        x0_preview: torch.Tensor,
        smc_state: FKSMCState,
        extra_tensors: Optional[List[torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Optional[List[torch.Tensor]], torch.Tensor]:
        """Score K particle previews, compute Boltzmann potentials, and resample if ESS drops.

        Args:
            particles: [K, ...] current latent/image/token states
            x0_preview: [K, 3, H, W] clean RGB preview images in [-1, 1]
            smc_state: mutable state tracking previous rewards and diagnostics
            extra_tensors: optional list of auxiliary [K, ...] tensors to resample in lockstep
        Returns:
            (resampled_particles, resampled_extra_tensors, current_rewards)
        """
        K = particles.shape[0]
        rewards = self.reward_fn(x0_preview).view(K)
        smc_state.reward_history.append(float(rewards.max().item()))

        if K == 1:
            smc_state.prev_rewards = rewards.clone()
            smc_state.ess_history.append(1.0)
            return particles, extra_tensors, rewards

        if self.potential_type == "diff" and smc_state.prev_rewards is not None:
            log_potentials = self.temperature * (rewards - smc_state.prev_rewards)
        else:
            log_potentials = self.temperature * rewards

        log_w = log_potentials - torch.logsumexp(log_potentials, dim=0)
        weights = torch.exp(log_w)
        ess = float((1.0 / (weights ** 2).sum()).item())
        smc_state.ess_history.append(ess)

        if ess < self.ess_threshold_ratio * K:
            idx = systematic_resample(weights)
            particles = particles[idx].clone()
            if extra_tensors is not None:
                extra_tensors = [t[idx].clone() for t in extra_tensors]
            smc_state.prev_rewards = rewards[idx].clone()
        else:
            smc_state.prev_rewards = rewards.clone()

        return particles, extra_tensors, rewards

    @torch.no_grad()
    def select_best(self, particles: torch.Tensor, x0_final: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Select the highest-reward particle at the end of sampling."""
        rewards = self.reward_fn(x0_final).view(particles.shape[0])
        best_idx = int(rewards.argmax().item())
        return x0_final[best_idx : best_idx + 1], rewards
