"""Zero-Shot (Training-Free) Inpainting Samplers across Diffusion and Flow Matching:
  1. Naive Mask Replacement (baseline exposing seam tearing)
  2. RePaint (Lugmayr et al., CVPR 2022) with resampling jump schedule
  3. PnP-Flow (ICLR 2025) — works with native Flow OR zero-shot reparameterized DDPM
  4. DAPS (CVPR 2025 Oral) — decoupled noise annealing + clean-space Langevin MCMC
  5. DAPS + FK-SMC & Flow-SDE + FK-SMC — interacting particle inference-time scaling
"""

from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional, Tuple

import torch

from core.ddpm_wrapper import OfficialDDPMWrapper
from core.fk_smc import FKSMCState, FeynmanKacSteerer


def get_repaint_schedule(
    total_steps: int = 250, jump_len: int = 10, jump_n_sample: int = 10
) -> List[int]:
    """Generate the RePaint resampling time schedule (indices in [0, total_steps-1])."""
    jumps: Dict[int, int] = {}
    for j in range(0, total_steps - jump_len, jump_len):
        jumps[j] = jump_n_sample - 1

    t = total_steps
    ts: List[int] = []
    while t >= 1:
        t -= 1
        ts.append(t)
        if jumps.get(t, 0) > 0:
            jumps[t] -= 1
            for _ in range(jump_len):
                t += 1
                ts.append(t)
    ts.append(-1)
    return ts


@torch.no_grad()
def sample_naive_replacement(
    ddpm: OfficialDDPMWrapper,
    y: torch.Tensor,
    mask: torch.Tensor,
    num_steps: int = 100,
) -> Tuple[torch.Tensor, int]:
    """Naive baseline: replace known region with forward-noised y at every step."""
    B = y.shape[0]
    device = y.device
    x = torch.randn_like(y)
    step_indices = torch.linspace(ddpm.num_timesteps - 1, 0, num_steps, device=device).long()
    nfe = 0

    for idx_i, t_val in enumerate(step_indices):
        t = torch.full((B,), int(t_val.item()), device=device, dtype=torch.long)
        x_prev, _ = ddpm.p_sample_step(x, t)
        nfe += B
        if idx_i < len(step_indices) - 1:
            t_next = torch.full((B,), int(step_indices[idx_i + 1].item()), device=device, dtype=torch.long)
            y_noised = ddpm.q_sample(y, t_next)
            x = mask * y_noised + (1.0 - mask) * x_prev
        else:
            x = mask * y + (1.0 - mask) * x_prev
    return x.clamp(-1.0, 1.0), nfe


@torch.no_grad()
def sample_repaint(
    ddpm: OfficialDDPMWrapper,
    y: torch.Tensor,
    mask: torch.Tensor,
    num_steps: int = 250,
    jump_len: int = 10,
    jump_n_sample: int = 10,
) -> Tuple[torch.Tensor, int]:
    """RePaint (CVPR 2022) with time-travel resampling jumps."""
    B = y.shape[0]
    device = y.device
    x = torch.randn_like(y)
    # Map sub-schedule [0..num_steps-1] onto [0..T-1]
    t_map = torch.linspace(0, ddpm.num_timesteps - 1, num_steps, device=device).long()
    schedule = get_repaint_schedule(num_steps, jump_len, jump_n_sample)
    nfe = 0

    for t_cur, t_next in zip(schedule[:-1], schedule[1:]):
        if t_next < t_cur:
            # Reverse denoising step
            t_real = t_map[t_cur].expand(B)
            x_prev, _ = ddpm.p_sample_step(x, t_real)
            nfe += B
            if t_next >= 0:
                t_next_real = t_map[t_next].expand(B)
                y_noised = ddpm.q_sample(y, t_next_real)
                x = mask * y_noised + (1.0 - mask) * x_prev
            else:
                x = mask * y + (1.0 - mask) * x_prev
        else:
            # Forward undo step (re-noise from t_cur to t_next = t_cur + 1)
            t_next_real = t_map[t_next].expand(B)
            beta_step = ddpm.betas[t_next_real].view(B, 1, 1, 1)
            x = torch.sqrt(1.0 - beta_step) * x + torch.sqrt(beta_step) * torch.randn_like(x)
    return x.clamp(-1.0, 1.0), nfe


@torch.no_grad()
def sample_pnp_flow(
    velocity_fn: Callable[[torch.Tensor, float], Tuple[torch.Tensor, torch.Tensor]],
    y: torch.Tensor,
    mask: torch.Tensor,
    num_steps: int = 100,
    data_lr: float = 0.5,
    obs_sigma: float = 0.0,
    z_init: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, int]:
    """PnP-Flow (ICLR 2025) operator-splitting inpainting on ANY Flow Matching velocity field.

    Works both on:
      - Zero-shot reparameterized DDPM (`ddpm.ddpm_as_flow_velocity`)
      - Native trained Flow Matching models
    """
    B = y.shape[0]
    x = torch.randn_like(y) if z_init is None else z_init.clone()
    taus = torch.linspace(1.0 - 1e-3, 1e-3, num_steps)
    nfe = 0

    for i, tau_val in enumerate(taus):
        tau = float(tau_val.item())
        # 1. Data-fidelity gradient step on visible region (soft when obs_sigma > 0)
        step_size = data_lr * (1.0 - tau + 0.1) / (1.0 + obs_sigma * 10.0)
        grad_data = mask * (x - y)
        z_grad = x - step_size * grad_data

        # 2. Re-project onto straight flow interpolation path at time tau
        eps = torch.randn_like(x)
        z_interp = (1.0 - tau) * z_grad + tau * eps

        # 3. Flow denoiser step (predict velocity -> 1-step clean estimate)
        v_pred, x0_pred = velocity_fn(z_interp, tau)
        nfe += B
        x = x0_pred.clamp(-1.0, 1.0)

    if obs_sigma == 0.0:
        x = mask * y + (1.0 - mask) * x
    return x.clamp(-1.0, 1.0), nfe


@torch.no_grad()
def sample_daps(
    ddpm: OfficialDDPMWrapper,
    y: torch.Tensor,
    mask: torch.Tensor,
    anneal_steps: int = 80,
    mcmc_steps: int = 50,
    mcmc_lr: float = 1e-4,
    obs_sigma: float = 0.01,
    steerer: Optional[FeynmanKacSteerer] = None,
    num_particles: int = 1,
    resample_every: int = 8,
) -> Tuple[torch.Tensor, int, Optional[FKSMCState]]:
    """Decoupled Annealing Posterior Sampling (DAPS, CVPR 2025 Oral) + optional FK-SMC.

    Natively handles noisy observations (obs_sigma > 0) without copying noise into output.
    """
    assert y.shape[0] == 1 or num_particles == 1, "Pass batch=1 when num_particles > 1."
    if num_particles > 1:
        y_p = y.repeat(num_particles, 1, 1, 1)
        m_p = mask.repeat(num_particles, 1, 1, 1)
    else:
        y_p, m_p = y, mask

    K = y_p.shape[0]
    device = y.device
    x_t = torch.randn_like(y_p)
    t_schedule = torch.linspace(ddpm.num_timesteps - 1, 1, anneal_steps, device=device).long()
    smc_state = FKSMCState() if steerer is not None else None
    nfe = 0

    for step_idx, t_val in enumerate(t_schedule):
        t = torch.full((K,), int(t_val.item()), device=device, dtype=torch.long)
        # 1. Tweedie 1-step clean estimate hat_x0(x_t)
        x0_hat, _, _ = ddpm.tweedie_x0(x_t, t, clip_denoised=True)
        nfe += K

        # 2. Clean-space Langevin MCMC (ZERO UNet calls, closed-form likelihood gradient)
        # Prior variance r_t^2 scales down as noise anneals
        alpha_bar = ddpm.alphas_cumprod[int(t_val.item())].item()
        r_t_sq = max(1e-4, (1.0 - alpha_bar) / max(alpha_bar, 1e-4))
        lr_t = mcmc_lr * min(1.0, r_t_sq)
        sigma_y_sq = max(obs_sigma ** 2, 1e-4)

        x0 = x0_hat.clone()
        for _ in range(mcmc_steps):
            grad_prior = (x0 - x0_hat) / r_t_sq
            grad_lik = m_p * (x0 - y_p) / sigma_y_sq
            noise_mcmc = torch.randn_like(x0)
            x0 = x0 - lr_t * (grad_prior + grad_lik) + math.sqrt(2.0 * lr_t) * noise_mcmc
            x0 = x0.clamp(-1.0, 1.0)

        # 3. Optional FK-SMC particle resampling
        if steerer is not None and smc_state is not None and (step_idx + 1) % resample_every == 0:
            x0, _, _ = steerer.maybe_resample(x0, x0, smc_state)

        # 4. Decoupled re-noising to next annealing level t_{next}
        if step_idx < len(t_schedule) - 1:
            t_next = torch.full((K,), int(t_schedule[step_idx + 1].item()), device=device, dtype=torch.long)
            x_t = ddpm.q_sample(x0, t_next)
        else:
            x_t = x0

    if steerer is not None and num_particles > 1:
        best_x, _ = steerer.select_best(x_t, x_t)
        return best_x.clamp(-1.0, 1.0), nfe, smc_state
    return x_t.clamp(-1.0, 1.0), nfe, smc_state


@torch.no_grad()
def sample_flow_sde_fk_smc(
    flow_velocity_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    y: torch.Tensor,
    mask: torch.Tensor,
    num_steps: int = 20,
    sde_eta: float = 0.5,
    steerer: Optional[FeynmanKacSteerer] = None,
    num_particles: int = 4,
    resample_every: int = 5,
) -> Tuple[torch.Tensor, int, Optional[FKSMCState]]:
    """Flow-SDE + FK-SMC: Architecture-agnostic particle steering applied to Flow Matching.

    Converts deterministic straight-line ODE into a marginal-preserving SDE with exploration
    noise proportional to sde_eta, enabling particle branching & Boltzmann resampling.
    """
    assert y.shape[0] == 1 or num_particles == 1
    y_p = y.repeat(num_particles, 1, 1, 1) if num_particles > 1 else y
    m_p = mask.repeat(num_particles, 1, 1, 1) if num_particles > 1 else mask
    K = y_p.shape[0]
    device = y.device

    # Start from corrupted bridge start x_1 = M * y + (1 - M) * eps
    z = m_p * y_p + (1.0 - m_p) * torch.randn_like(y_p)
    dt = 1.0 / num_steps
    smc_state = FKSMCState() if steerer is not None else None
    nfe = 0

    for i in range(num_steps):
        tau = 1.0 - i * dt
        t_tensor = torch.full((K,), tau, device=device, dtype=z.dtype)
        v = flow_velocity_fn(z, y_p, m_p, t_tensor)
        nfe += K

        # 1-step linear extrapolation to clean estimate hat_x0 = z_tau - tau * v
        x0_preview = (z - tau * v).clamp(-1.0, 1.0)

        if i < num_steps - 1:
            # Equivalent-marginal SDE drift correction + diffusion noise in missing region
            sigma_t = sde_eta * math.sqrt(max(tau * (1.0 - tau), 1e-5))
            z_next = z - dt * v + (1.0 - m_p) * sigma_t * math.sqrt(dt) * torch.randn_like(z)
            # Keep visible anchor clean
            z = m_p * y_p + (1.0 - m_p) * z_next
        else:
            z = m_p * y_p + (1.0 - m_p) * x0_preview

        if steerer is not None and smc_state is not None and (i + 1) % resample_every == 0 and i < num_steps - 1:
            z, _, _ = steerer.maybe_resample(z, x0_preview, smc_state)

    if steerer is not None and num_particles > 1:
        best_x, _ = steerer.select_best(z, z)
        return best_x.clamp(-1.0, 1.0), nfe, smc_state
    return z.clamp(-1.0, 1.0), nfe, smc_state
