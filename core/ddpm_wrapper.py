"""Wrapper for official celeba256_250000.pt (IDDPM 6-channel UNet).

Provides:
  1. Exact VP-SDE schedule (betas, alphas_cumprod, posterior_variance tilde_beta_t)
  2. 6-channel parsing: eps_pred ([:3]) + learned log-variance interpolation ([3:])
  3. Tweedie 1-step clean estimate hat_x0(x_t, t)
  4. Training-free VP-SDE (DDPM) -> Straight-Line Flow Matching velocity reparameterization
  5. Official Guided-Diffusion UNet builder + Google Drive checkpoint downloader
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def make_beta_schedule(
    num_timesteps: int = 1000, schedule: str = "linear"
) -> torch.Tensor:
    if schedule == "linear":
        scale = 1000.0 / num_timesteps
        beta_start = scale * 0.0001
        beta_end = scale * 0.02
        return torch.linspace(beta_start, beta_end, num_timesteps, dtype=torch.float64)
    elif schedule == "cosine":
        steps = torch.arange(num_timesteps + 1, dtype=torch.float64) / num_timesteps
        f = torch.cos((steps + 0.008) / 1.008 * math.pi * 0.5) ** 2
        alphas_cumprod = f / f[0]
        betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return betas.clamp(max=0.999)
    raise ValueError(f"Unsupported schedule: {schedule}")


class TinyUNet6Ch(nn.Module):
    """Compact 6-channel UNet with identical [B,3,H,W] -> [B,6,H,W] contract for CPU tests."""

    def __init__(self, base_ch: int = 32):
        super().__init__()
        self.time_mlp = nn.Sequential(
            nn.Linear(1, base_ch),
            nn.SiLU(),
            nn.Linear(base_ch, base_ch),
        )
        self.enc1 = nn.Conv2d(3, base_ch, 3, padding=1)
        self.enc2 = nn.Conv2d(base_ch, base_ch * 2, 3, stride=2, padding=1)
        self.mid = nn.Conv2d(base_ch * 2, base_ch * 2, 3, padding=1)
        self.dec1 = nn.ConvTranspose2d(base_ch * 2, base_ch, 4, stride=2, padding=1)
        self.out = nn.Conv2d(base_ch * 2, 6, 3, padding=1)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_mlp((t.float() / 1000.0).view(-1, 1))[:, :, None, None]
        h1 = F.silu(self.enc1(x) + t_emb)
        h2 = F.silu(self.enc2(h1))
        hm = F.silu(self.mid(h2))
        hd = F.silu(self.dec1(hm))
        if hd.shape[-2:] != h1.shape[-2:]:
            hd = F.interpolate(hd, size=h1.shape[-2:], mode="bilinear", align_corners=False)
        return self.out(torch.cat([hd, h1], dim=1))


class OfficialDDPMWrapper(nn.Module):
    """Unified mathematical interface around celeba256_250000.pt (or compatible 6-ch UNet)."""

    def __init__(
        self,
        unet: nn.Module,
        num_timesteps: int = 1000,
        schedule: str = "linear",
        learn_sigma: bool = True,
    ):
        super().__init__()
        self.unet = unet
        self.num_timesteps = num_timesteps
        self.learn_sigma = learn_sigma

        betas = make_beta_schedule(num_timesteps, schedule)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = torch.cat([torch.ones(1, dtype=torch.float64), alphas_cumprod[:-1]])

        posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        posterior_log_variance_clipped = torch.log(
            torch.cat([posterior_variance[1:2], posterior_variance[1:]]).clamp(min=1e-20)
        )
        posterior_mean_coef1 = betas * torch.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        posterior_mean_coef2 = (1.0 - alphas_cumprod_prev) * torch.sqrt(alphas) / (1.0 - alphas_cumprod)

        self.register_buffer("betas", betas.float())
        self.register_buffer("alphas", alphas.float())
        self.register_buffer("alphas_cumprod", alphas_cumprod.float())
        self.register_buffer("alphas_cumprod_prev", alphas_cumprod_prev.float())
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod).float())
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod).float())
        self.register_buffer("posterior_variance", posterior_variance.float())
        self.register_buffer("posterior_log_variance_clipped", posterior_log_variance_clipped.float())
        self.register_buffer("log_betas", torch.log(betas.clamp(min=1e-20)).float())
        self.register_buffer("posterior_mean_coef1", posterior_mean_coef1.float())
        self.register_buffer("posterior_mean_coef2", posterior_mean_coef2.float())

    def _extract(self, buf: torch.Tensor, t: torch.Tensor, shape: Tuple[int, ...]) -> torch.Tensor:
        out = buf.gather(0, t.long())
        return out.view(t.shape[0], *([1] * (len(shape) - 1)))

    def q_sample(
        self, x_0: torch.Tensor, t: torch.Tensor, noise: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Closed-form forward corruption: x_t = sqrt(alpha_bar_t) x_0 + sqrt(1 - alpha_bar_t) eps."""
        if noise is None:
            noise = torch.randn_like(x_0)
        c1 = self._extract(self.sqrt_alphas_cumprod, t, x_0.shape)
        c2 = self._extract(self.sqrt_one_minus_alphas_cumprod, t, x_0.shape)
        return c1 * x_0 + c2 * noise

    def predict_eps_and_logvar(
        self, x_t: torch.Tensor, t: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Parse 6-channel IDDPM output into (eps_pred, model_log_variance)."""
        raw = self.unet(x_t, t).float()
        if self.learn_sigma and raw.shape[1] == 6:
            eps_pred, var_values = torch.chunk(raw, 2, dim=1)
            # Map [-1, 1] -> [0, 1] interpolation between log(tilde_beta_t) and log(beta_t)
            frac = (var_values + 1.0) * 0.5
            min_log = self._extract(self.posterior_log_variance_clipped, t, x_t.shape)
            max_log = self._extract(self.log_betas, t, x_t.shape)
            model_log_var = frac * max_log + (1.0 - frac) * min_log
        else:
            eps_pred = raw[:, :3]
            model_log_var = self._extract(self.posterior_log_variance_clipped, t, x_t.shape)
        return eps_pred, model_log_var

    def tweedie_x0(
        self, x_t: torch.Tensor, t: torch.Tensor, clip_denoised: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute 1-step Tweedie clean estimate hat_x0 from x_t and t."""
        eps_pred, model_log_var = self.predict_eps_and_logvar(x_t, t)
        sqrt_ab = self._extract(self.sqrt_alphas_cumprod, t, x_t.shape)
        sqrt_1m_ab = self._extract(self.sqrt_one_minus_alphas_cumprod, t, x_t.shape)
        x0_pred = (x_t - sqrt_1m_ab * eps_pred) / sqrt_ab.clamp(min=1e-6)
        if clip_denoised:
            x0_pred = x0_pred.clamp(-1.0, 1.0)
        return x0_pred, eps_pred, model_log_var

    def p_sample_step(
        self, x_t: torch.Tensor, t: torch.Tensor, clip_denoised: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Single IDDPM reverse step p_theta(x_{t-1} | x_t)."""
        x0_pred, _, model_log_var = self.tweedie_x0(x_t, t, clip_denoised=clip_denoised)
        c1 = self._extract(self.posterior_mean_coef1, t, x_t.shape)
        c2 = self._extract(self.posterior_mean_coef2, t, x_t.shape)
        mean = c1 * x0_pred + c2 * x_t
        noise = torch.randn_like(x_t)
        nonzero_mask = (t > 0).float().view(-1, *([1] * (x_t.ndim - 1)))
        x_prev = mean + nonzero_mask * torch.exp(0.5 * model_log_var) * noise
        return x_prev, x0_pred

    def ddpm_as_flow_velocity(
        self, z_tau: torch.Tensor, tau: float | torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Zero-training VP-SDE (DDPM) -> Straight-Line Flow Matching velocity reparameterization.

        Straight-line path: z_tau = (1 - tau) * x_0 + tau * eps, tau in (0, 1).
        Rescaling by s(tau) = sqrt((1 - tau)^2 + tau^2) maps z_tau onto the VP-SDE arc
        with matched signal-to-noise ratio sqrt(alpha_bar_t) = (1 - tau) / s(tau).
        Velocity field: v(z_tau, tau) = hat_eps - hat_x0.
        """
        B = z_tau.shape[0]
        if isinstance(tau, float):
            tau_t = torch.full((B,), tau, device=z_tau.device, dtype=z_tau.dtype)
        else:
            tau_t = tau.to(device=z_tau.device, dtype=z_tau.dtype).view(B)

        tau_clamped = tau_t.clamp(1e-4, 1.0 - 1e-4)
        s = torch.sqrt((1.0 - tau_clamped) ** 2 + tau_clamped ** 2)
        target_sqrt_ab = (1.0 - tau_clamped) / s  # [B]

        # Find nearest discrete timestep t in [0, T-1] matching sqrt_alphas_cumprod
        diffs = (self.sqrt_alphas_cumprod.unsqueeze(0) - target_sqrt_ab.unsqueeze(1)).abs()
        t_idx = diffs.argmin(dim=1)  # [B]

        x_t = z_tau / s.view(B, 1, 1, 1)
        x0_pred, eps_pred, _ = self.tweedie_x0(x_t, t_idx, clip_denoised=True)
        v_pred = eps_pred - x0_pred
        return v_pred, x0_pred


def download_official_celeba_ckpt(
    save_path: str = "checkpoints/celeba256_250000.pt",
    gdrive_file_id: str = "1norNWWGYP3EZ_o05DmoW1ryKuKMmhlCX",
) -> Path:
    """Download official celeba256_250000.pt from Google Drive via gdown if missing."""
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        import gdown

        url = f"https://drive.google.com/uc?id={gdrive_file_id}"
        gdown.download(url, str(path), quiet=False)
    return path


def _patch_guided_diffusion_checkpoint() -> None:
    """Patch guided_diffusion's CheckpointFunction to preserve torch.amp.autocast in backward."""
    import guided_diffusion.nn as gd_nn

    if getattr(gd_nn.CheckpointFunction, "_autocast_patched", False):
        return

    class AutocastCheckpointFunction(torch.autograd.Function):
        @staticmethod
        def forward(ctx, run_function, length, *args):
            ctx.run_function = run_function
            ctx.input_tensors = list(args[:length])
            ctx.input_params = list(args[length:])
            ctx.cuda_autocast = torch.is_autocast_enabled("cuda")
            ctx.cuda_dtype = torch.get_autocast_dtype("cuda") if ctx.cuda_autocast else torch.float32
            ctx.cpu_autocast = torch.is_autocast_enabled("cpu")
            ctx.cpu_dtype = torch.get_autocast_dtype("cpu") if ctx.cpu_autocast else torch.bfloat16
            with torch.no_grad():
                output_tensors = ctx.run_function(*ctx.input_tensors)
            return output_tensors

        @staticmethod
        def backward(ctx, *output_grads):
            ctx.input_tensors = [x.detach().requires_grad_(True) for x in ctx.input_tensors]
            with (
                torch.enable_grad(),
                torch.amp.autocast("cuda", dtype=ctx.cuda_dtype, enabled=ctx.cuda_autocast),
                torch.amp.autocast("cpu", dtype=ctx.cpu_dtype, enabled=ctx.cpu_autocast),
            ):
                shallow_copies = [x.view_as(x) for x in ctx.input_tensors]
                output_tensors = ctx.run_function(*shallow_copies)
            input_grads = torch.autograd.grad(
                output_tensors,
                ctx.input_tensors + ctx.input_params,
                output_grads,
                allow_unused=True,
            )
            del ctx.input_tensors
            del ctx.input_params
            del output_tensors
            return (None, None) + input_grads

    AutocastCheckpointFunction._autocast_patched = True
    gd_nn.CheckpointFunction = AutocastCheckpointFunction

    import guided_diffusion.unet as gd_unet

    if not getattr(gd_unet.AttentionBlock, "_use_ckpt_patched", False):
        def _attn_forward(self, x):
            return gd_nn.checkpoint(self._forward, (x,), self.parameters(), self.use_checkpoint)

        gd_unet.AttentionBlock.forward = _attn_forward
        gd_unet.AttentionBlock._use_ckpt_patched = True


def load_official_guided_diffusion_unet(
    checkpoint_path: str,
    device: str = "cuda",
    use_checkpoint: bool = False,
) -> OfficialDDPMWrapper:
    """Load celeba256_250000.pt into openai/guided-diffusion UNetModel architecture."""
    try:
        from guided_diffusion.script_util import create_model
    except ImportError as exc:
        raise ImportError(
            "Install guided-diffusion via: pip install git+https://github.com/openai/guided-diffusion.git"
        ) from exc

    _patch_guided_diffusion_checkpoint()

    unet = create_model(
        image_size=256,
        num_channels=256,
        num_res_blocks=2,
        channel_mult="",
        learn_sigma=True,
        class_cond=False,
        use_checkpoint=use_checkpoint,
        attention_resolutions="32,16,8",
        num_heads=4,
        num_head_channels=64,
        num_heads_upsample=-1,
        use_scale_shift_norm=True,
        dropout=0.0,
        resblock_updown=True,
        use_fp16=False,
        use_new_attention_order=False,
    )
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    unet.load_state_dict(state)
    unet.eval().to(device)
    for p in unet.parameters():
        p.requires_grad_(False)
    return OfficialDDPMWrapper(unet=unet, num_timesteps=1000, schedule="linear", learn_sigma=True).to(device)
