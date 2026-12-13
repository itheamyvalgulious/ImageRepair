"""Stage 2A: Bridge Flow Matching (Corrupted-Start Straight-Line Flow).

Supports two architecture adaptations on top of any UNet backbone (official celeba256_250000.pt
or TinyUNet6Ch):
  1. `brushnet_dual` : Parallel condition encoder branch for [z_t, y, M] fused via Zero-Conv
  2. `concat_7ch`    : Zero-initialized channel expansion (3 -> 7 input channels)

Straight-line Bridge Path:
    x_1 = M * y + (1 - M) * eps        (corrupted start: visible kept, missing = Gaussian noise)
    z_t = (1 - t) * x_0 + t * x_1      (linear interpolation, t in [0, 1])
    u_t = x_1 - x_0                    (constant velocity target)
"""

from __future__ import annotations

import copy
import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def zero_module(module: nn.Module) -> nn.Module:
    """Zero-initialize parameters of a layer (ControlNet / BrushNet zero-conv trick)."""
    for p in module.parameters():
        nn.init.zeros_(p)
    return module


class BridgeFlowUNet(nn.Module):
    """Wraps a 3-channel UNet (e.g. official celeba256_250000.pt) into a Bridge Flow model."""

    def __init__(self, base_unet: nn.Module, arch_mode: str = "brushnet_dual", cond_ch: int = 32):
        super().__init__()
        self.base_unet = base_unet
        self.arch_mode = arch_mode

        if arch_mode == "brushnet_dual":
            # Dedicated lightweight dual-branch condition encoder for [z_t(3), y(3), M(1)] -> 3-ch zero-conv residual
            self.cond_branch = nn.Sequential(
                nn.Conv2d(7, cond_ch, kernel_size=3, padding=1),
                nn.GroupNorm(8, cond_ch),
                nn.SiLU(),
                nn.Conv2d(cond_ch, cond_ch, kernel_size=3, padding=1),
                nn.GroupNorm(8, cond_ch),
                nn.SiLU(),
                nn.Conv2d(cond_ch, cond_ch, kernel_size=3, padding=1),
                nn.GroupNorm(8, cond_ch),
                nn.SiLU(),
            )
            self.zero_in = zero_module(nn.Conv2d(cond_ch, 3, kernel_size=1))
            self.zero_out = zero_module(nn.Conv2d(cond_ch, 3, kernel_size=1))
        elif arch_mode == "concat_7ch":
            # Zero-initialized 7->3 adapter preserving exact pretrained input distribution at step 0
            self.in_adapter = nn.Conv2d(7, 3, kernel_size=1)
            nn.init.zeros_(self.in_adapter.weight)
            nn.init.zeros_(self.in_adapter.bias)
            with torch.no_grad():
                for c in range(3):
                    self.in_adapter.weight[c, c, 0, 0] = 1.0
        else:
            raise ValueError(f"Unsupported arch_mode: {arch_mode}")

    def forward(
        self, z_t: torch.Tensor, y: torch.Tensor, mask: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        """Predict velocity field v_theta(z_t, y, M, t) with shape [B, 3, H, W].

        Args:
            z_t: [B, 3, H, W] interpolated image at continuous time t in [0, 1]
            y: [B, 3, H, W] observed corrupted image
            mask: [B, 1, H, W] binary mask (1=known, 0=missing)
            t: [B] continuous time in [0, 1] (mapped internally to 0..999 for DDPM UNet)
        """
        t_discrete = (t.clamp(0.0, 1.0) * 999.0).to(z_t.dtype)
        cond_in = torch.cat([z_t, y, mask], dim=1)

        if self.arch_mode == "brushnet_dual":
            c_feat = self.cond_branch(cond_in)
            z_in = z_t + self.zero_in(c_feat)
            raw = self.base_unet(z_in, t_discrete)
            v = raw[:, :3] + self.zero_out(c_feat)
        else:
            z_in = self.in_adapter(cond_in)
            raw = self.base_unet(z_in, t_discrete)
            v = raw[:, :3]
        return v


def compute_cfm_loss(
    model: BridgeFlowUNet,
    x_0: torch.Tensor,
    y: torch.Tensor,
    mask: torch.Tensor,
    mask_loss_weight: float = 2.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Conditional Flow Matching (CFM) loss on straight corrupted-to-clean bridge paths."""
    B = x_0.shape[0]
    device = x_0.device
    t = torch.rand(B, device=device, dtype=x_0.dtype)
    eps = torch.randn_like(x_0)

    # Corrupted bridge start: known region kept from y, missing region = pure Gaussian noise
    x_1 = mask * y + (1.0 - mask) * eps
    t_view = t.view(B, 1, 1, 1)
    z_t = (1.0 - t_view) * x_0 + t_view * x_1
    target_v = x_1 - x_0

    pred_v = model(z_t, y, mask, t)
    sq_err = (pred_v - target_v) ** 2
    pixel_weights = mask + mask_loss_weight * (1.0 - mask)
    loss = (sq_err * pixel_weights).mean()
    return loss, {"cfm_loss": float(loss.item())}


def slerp_noise(eps_a: torch.Tensor, eps_b: torch.Tensor, alpha: float) -> torch.Tensor:
    """Spherical linear interpolation between two Gaussian noise tensors (for Q3 determinism study)."""
    a_flat = eps_a.flatten(1)
    b_flat = eps_b.flatten(1)
    cos_omega = F.cosine_similarity(a_flat, b_flat, dim=-1).clamp(-0.9999, 0.9999)
    omega = torch.acos(cos_omega).view(-1, *([1] * (eps_a.ndim - 1)))
    sin_omega = torch.sin(omega).clamp(min=1e-6)
    c1 = torch.sin((1.0 - alpha) * omega) / sin_omega
    c2 = torch.sin(alpha * omega) / sin_omega
    return c1 * eps_a + c2 * eps_b


@torch.no_grad()
def sample_bridge_flow_ode(
    model: BridgeFlowUNet,
    y: torch.Tensor,
    mask: torch.Tensor,
    num_steps: int = 20,
    eps_init: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, int]:
    """Deterministic Euler ODE integration from corrupted bridge start x_1 -> clean x_0."""
    B = y.shape[0]
    device = y.device
    eps = torch.randn_like(y) if eps_init is None else eps_init
    z = mask * y + (1.0 - mask) * eps
    dt = 1.0 / num_steps
    nfe = 0

    for i in range(num_steps):
        tau = 1.0 - i * dt
        t = torch.full((B,), tau, device=device, dtype=z.dtype)
        v = model(z, y, mask, t)
        nfe += B
        z = z - dt * v
        z = mask * y + (1.0 - mask) * z

    return z.clamp(-1.0, 1.0), nfe


def bridge_flow_sde_step_logprob_and_v(
    model: BridgeFlowUNet,
    z_t: torch.Tensor,
    z_next: torch.Tensor,
    y: torch.Tensor,
    mask: torch.Tensor,
    tau: float,
    dt: float,
    sde_eta: float = 0.7,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Compute Gaussian transition log-prob, predicted velocity v, and step std for ODE-to-SDE Flow-GRPO."""
    B = z_t.shape[0]
    t = torch.full((B,), tau, device=z_t.device, dtype=z_t.dtype)
    v = model(z_t, y, mask, t)
    mean = (z_t - dt * v).float()
    std = max(sde_eta * math.sqrt(max(tau * (1.0 - tau), 0.04)) * math.sqrt(dt), 1e-4)

    missing = (1.0 - mask).float()
    diff_sq = ((z_next.float() - mean) / std) ** 2
    n_miss = (missing.sum(dim=(1, 2, 3)) * z_t.shape[1]).clamp(min=1.0)
    log_prob = -0.5 * ((diff_sq + 2.0 * math.log(std) + math.log(2.0 * math.pi)) * missing).sum(
        dim=(1, 2, 3)
    ) / n_miss
    return log_prob, v, std


def bridge_flow_sde_step_logprob(
    model: BridgeFlowUNet,
    z_t: torch.Tensor,
    z_next: torch.Tensor,
    y: torch.Tensor,
    mask: torch.Tensor,
    tau: float,
    dt: float,
    sde_eta: float = 0.7,
) -> torch.Tensor:
    """Compute Gaussian transition log-prob log p_theta(z_{t-dt} | z_t) for ODE-to-SDE Flow-GRPO."""
    log_prob, _, _ = bridge_flow_sde_step_logprob_and_v(model, z_t, z_next, y, mask, tau, dt, sde_eta)
    return log_prob


@torch.no_grad()
def sample_bridge_flow_sde_with_trajectory(
    model: BridgeFlowUNet,
    y: torch.Tensor,
    mask: torch.Tensor,
    num_steps: int = 10,
    sde_eta: float = 0.7,
) -> Tuple[torch.Tensor, List[Dict[str, torch.Tensor]]]:
    """Roll out Flow-SDE trajectories and record (z_t, z_next, tau, old_log_prob) for Flow-GRPO."""
    B = y.shape[0]
    device = y.device
    z = mask * y + (1.0 - mask) * torch.randn_like(y)
    dt = 1.0 / num_steps
    traj: List[Dict[str, torch.Tensor]] = []

    for i in range(num_steps):
        tau = 1.0 - i * dt
        t = torch.full((B,), tau, device=device, dtype=z.dtype)
        v = model(z, y, mask, t)
        mean = z - dt * v
        if i < num_steps - 1:
            std = max(sde_eta * math.sqrt(max(tau * (1.0 - tau), 0.04)) * math.sqrt(dt), 1e-4)
            z_next = mask * y + (1.0 - mask) * (mean + std * torch.randn_like(z))
            log_p = bridge_flow_sde_step_logprob(model, z, z_next, y, mask, tau, dt, sde_eta)
            traj.append({"z_t": z.detach(), "z_next": z_next.detach(), "tau": tau, "old_log_p": log_p.detach()})
            z = z_next
        else:
            z = (mask * y + (1.0 - mask) * mean).clamp(-1.0, 1.0)

    return z.clamp(-1.0, 1.0), traj
