"""Stage 3: Non-Diffusion Latent Mini-MAR (Masked Autoregressive Model without VQ).

Inspired by Li et al., "Autoregressive Image Generation without Vector Quantization"
(NeurIPS 2024 Spotlight).
  - Continuous latent space via SD-VAE (32x32x4 -> 2x2 patchify -> 16x16 = 256 tokens of dim 16)
  - Bidirectional Transformer with 2D sin-cos positional embeddings
  - Lightweight 3-layer residual AdaLN-MLP Diffusion Loss Head per masked token
  - Native boundary-first iterative unmasking inpainting (zero global image noising)
  - Architecture-agnostic FK-SMC particle steering for MAR (`inpaint_mar_fk_smc`)
"""

from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from core.fk_smc import FKSMCState, FeynmanKacSteerer


def patchify_latents(latents: torch.Tensor, patch_size: int = 2) -> torch.Tensor:
    """[B, C, H, W] -> [B, (H/p)*(W/p), C*p*p]."""
    B, C, H, W = latents.shape
    p = patch_size
    assert H % p == 0 and W % p == 0
    gh, gw = H // p, W // p
    x = latents.view(B, C, gh, p, gw, p)
    x = x.permute(0, 2, 4, 1, 3, 5).contiguous()
    return x.view(B, gh * gw, C * p * p)


def unpatchify_latents(
    tokens: torch.Tensor, grid_h: int, grid_w: int, channels: int = 4, patch_size: int = 2
) -> torch.Tensor:
    """[B, gh*gw, C*p*p] -> [B, C, gh*p, gw*p]."""
    B, N, D = tokens.shape
    p = patch_size
    assert N == grid_h * grid_w and D == channels * p * p
    x = tokens.view(B, grid_h, grid_w, channels, p, p)
    x = x.permute(0, 3, 1, 4, 2, 5).contiguous()
    return x.view(B, channels, grid_h * p, grid_w * p)


def downsample_mask_to_tokens(mask: torch.Tensor, grid_h: int = 16, grid_w: int = 16) -> torch.Tensor:
    """Downsample pixel mask [B, 1, H, W] (1=known, 0=missing) to token mask [B, gh*gw].

    A token is marked known (1.0) only if >= 95% of its pixels are visible, preventing
    masked border bleed into known tokens.
    """
    m_small = F.avg_pool2d(mask, kernel_size=mask.shape[-1] // grid_h)
    return (m_small.view(mask.shape[0], -1) >= 0.95).float()


def build_2d_sincos_pos_embed(grid_h: int, grid_w: int, embed_dim: int) -> torch.Tensor:
    """Deterministic 2D sinusoidal positional embeddings [1, grid_h*grid_w, embed_dim]."""
    assert embed_dim % 4 == 0
    half = embed_dim // 2
    omega = torch.arange(half // 2, dtype=torch.float32) / (half // 2)
    omega = 1.0 / (10000.0 ** omega)

    y = torch.arange(grid_h, dtype=torch.float32)
    x = torch.arange(grid_w, dtype=torch.float32)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    out_y = torch.einsum("n,d->nd", yy.reshape(-1), omega)
    out_x = torch.einsum("n,d->nd", xx.reshape(-1), omega)
    pos = torch.cat([torch.sin(out_y), torch.cos(out_y), torch.sin(out_x), torch.cos(out_x)], dim=-1)
    return pos.unsqueeze(0)


class LatentVAEWrapper(nn.Module):
    """Wraps diffusers AutoencoderKL (sd-vae-ft-ema) or a lightweight CPU fallback AE."""

    def __init__(
        self,
        model_id: str = "stabilityai/sd-vae-ft-ema",
        device: str = "cpu",
        allow_fallback: bool = True,
        scaling_factor: float = 0.18215,
    ):
        super().__init__()
        self.scaling_factor = scaling_factor
        self.backend = "fallback"
        try:
            from diffusers import AutoencoderKL

            self.vae = AutoencoderKL.from_pretrained(model_id).eval().to(device)
            for p in self.vae.parameters():
                p.requires_grad_(False)
            self.backend = "sd_vae"
        except Exception:
            if not allow_fallback:
                raise
            # Deterministic 8x downsampling conv autoencoder for CPU unit tests
            self.enc = nn.Sequential(
                nn.Conv2d(3, 16, 4, stride=2, padding=1),
                nn.SiLU(),
                nn.Conv2d(16, 32, 4, stride=2, padding=1),
                nn.SiLU(),
                nn.Conv2d(32, 4, 4, stride=2, padding=1),
            ).eval().to(device)
            self.dec = nn.Sequential(
                nn.ConvTranspose2d(4, 32, 4, stride=2, padding=1),
                nn.SiLU(),
                nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1),
                nn.SiLU(),
                nn.ConvTranspose2d(16, 3, 4, stride=2, padding=1),
                nn.Tanh(),
            ).eval().to(device)
            for p in self.parameters():
                p.requires_grad_(False)

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        if self.backend == "sd_vae":
            return self.vae.encode(x).latent_dist.mean * self.scaling_factor
        return self.enc(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Differentiable decode (allows gradients through decoder for MAR + ArcFace-GAN)."""
        if self.backend == "sd_vae":
            return self.vae.decode(z / self.scaling_factor).sample.clamp(-1.0, 1.0)
        return self.dec(z).clamp(-1.0, 1.0)


class ResMLPBlock(nn.Module):
    """AdaLN-modulated residual MLP block for per-token continuous distribution modeling."""

    def __init__(self, width: int):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(width, 3 * width))
        self.fc1 = nn.Linear(width, width)
        self.fc2 = nn.Linear(width, width)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        shift, scale, gate = self.ada(cond).chunk(3, dim=-1)
        h = self.norm(x) * (1.0 + scale) + shift
        h = self.fc2(F.silu(self.fc1(h)))
        return x + gate * h


class DiffusionLossMLPHead(nn.Module):
    """Lightweight per-token Diffusion Loss head modeling p(z^(k) | c_k) without VQ."""

    def __init__(
        self,
        token_dim: int = 16,
        cond_dim: int = 512,
        width: int = 512,
        depth: int = 3,
        num_steps: int = 100,
    ):
        super().__init__()
        self.token_dim = token_dim
        self.num_steps = num_steps

        self.in_proj = nn.Linear(token_dim, width)
        self.cond_proj = nn.Linear(cond_dim, width)
        self.time_mlp = nn.Sequential(nn.Linear(1, width), nn.SiLU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList([ResMLPBlock(width) for _ in range(depth)])
        self.out_norm = nn.LayerNorm(width)
        self.out_proj = nn.Linear(width, token_dim)

        betas = torch.linspace(1e-4, 0.02, num_steps, dtype=torch.float64)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = torch.cat([torch.ones(1, dtype=torch.float64), alphas_cumprod[:-1]])
        posterior_var = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)

        self.register_buffer("betas", betas.float())
        self.register_buffer("alphas", alphas.float())
        self.register_buffer("alphas_cumprod", alphas_cumprod.float())
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod).float())
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod).float())
        self.register_buffer("posterior_std", torch.sqrt(posterior_var.clamp(min=1e-6)).float())

    def predict_eps(self, z_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """Predict per-token noise: z_t [M, D], t [M], cond [M, cond_dim] -> [M, D]."""
        c = self.cond_proj(cond) + self.time_mlp((t.float() / self.num_steps).unsqueeze(-1))
        h = self.in_proj(z_t)
        for blk in self.blocks:
            h = blk(h, c)
        return self.out_proj(self.out_norm(h))

    def compute_loss(self, target: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """Diffusion Loss on masked tokens: target [M, D], cond [M, cond_dim]."""
        M = target.shape[0]
        t = torch.randint(0, self.num_steps, (M,), device=target.device)
        eps = torch.randn_like(target)
        s1 = self.sqrt_alphas_cumprod[t].unsqueeze(-1)
        s2 = self.sqrt_one_minus_alphas_cumprod[t].unsqueeze(-1)
        z_t = s1 * target + s2 * eps
        eps_pred = self.predict_eps(z_t, t, cond)
        return F.mse_loss(eps_pred, eps)

    def reverse_step_params(
        self, z_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute Gaussian reverse mean and std for p_theta(z_{t-1} | z_t, c)."""
        eps_pred = self.predict_eps(z_t, t, cond)
        a_t = self.alphas[t].unsqueeze(-1)
        b_t = self.betas[t].unsqueeze(-1)
        sqrt_1m_ab = self.sqrt_one_minus_alphas_cumprod[t].unsqueeze(-1)
        mean = (1.0 / torch.sqrt(a_t)) * (z_t - (b_t / sqrt_1m_ab.clamp(min=1e-5)) * eps_pred)
        std = self.posterior_std[t].unsqueeze(-1)
        return mean, std

    def step_log_prob(
        self, z_t: torch.Tensor, z_prev: torch.Tensor, t: torch.Tensor, cond: torch.Tensor
    ) -> torch.Tensor:
        """Exact Gaussian log-prob per token [M] for MAR-GRPO policy optimization."""
        mean, std = self.reverse_step_params(z_t, t, cond)
        diff_sq = ((z_prev - mean) / std.clamp(min=1e-4)) ** 2
        return -0.5 * (diff_sq + 2.0 * torch.log(std.clamp(min=1e-4)) + math.log(2.0 * math.pi)).mean(dim=-1)

    def sample(
        self,
        cond: torch.Tensor,
        num_steps: int = 20,
        record_traj: bool = False,
        differentiable: bool = False,
    ) -> Tuple[torch.Tensor, Optional[List[Dict[str, torch.Tensor]]]]:
        """Sample continuous tokens [M, D] from Gaussian noise conditioned on cond [M, cond_dim]."""
        M = cond.shape[0]
        device = cond.device
        z = torch.randn(M, self.token_dim, device=device, dtype=cond.dtype)
        t_seq = torch.linspace(self.num_steps - 1, 0, num_steps, device=device).long()
        traj = [] if record_traj else None

        ctx = torch.enable_grad() if differentiable else torch.no_grad()
        with ctx:
            for idx, t_val in enumerate(t_seq):
                t = torch.full((M,), int(t_val.item()), device=device, dtype=torch.long)
                mean, std = self.reverse_step_params(z, t, cond)
                if idx < len(t_seq) - 1:
                    z_prev = mean + std * torch.randn_like(z)
                    if record_traj and traj is not None:
                        lp = self.step_log_prob(z, z_prev, t, cond)
                        traj.append(
                            {
                                "z_t": z.detach(),
                                "z_prev": z_prev.detach(),
                                "t": t.detach(),
                                "old_lp": lp.detach(),
                            }
                        )
                    z = z_prev
                else:
                    z = mean
        return z, traj


class MiniMAR(nn.Module):
    """Bidirectional Masked Autoregressive Transformer + Per-Token Diffusion Loss Head."""

    def __init__(
        self,
        grid_size: int = 16,
        token_dim: int = 16,
        embed_dim: int = 512,
        depth: int = 12,
        num_heads: int = 8,
        mlp_head_depth: int = 3,
        mlp_head_width: int = 512,
        mlp_diff_steps: int = 100,
    ):
        super().__init__()
        self.grid_size = grid_size
        self.num_tokens = grid_size * grid_size
        self.token_dim = token_dim
        self.embed_dim = embed_dim

        self.token_in = nn.Linear(token_dim, embed_dim)
        self.mask_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.register_buffer("pos_embed", build_2d_sincos_pos_embed(grid_size, grid_size, embed_dim))

        enc_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=depth)
        self.norm_out = nn.LayerNorm(embed_dim)
        # Fast deterministic mean preview head for intermediate FK-SMC scoring & differentiable GAN
        self.preview_head = nn.Linear(embed_dim, token_dim)
        self.diff_head = DiffusionLossMLPHead(
            token_dim=token_dim,
            cond_dim=embed_dim,
            width=mlp_head_width,
            depth=mlp_head_depth,
            num_steps=mlp_diff_steps,
        )

    def encode_context(self, tokens: torch.Tensor, known_mask: torch.Tensor) -> torch.Tensor:
        """Run bidirectional Transformer over known tokens + [MASK] placeholders.

        Args:
            tokens: [B, N, D] continuous latent tokens
            known_mask: [B, N] binary mask (1=known, 0=masked)
        Returns:
            cond: [B, N, embed_dim] contextual conditioning vector per token
        """
        B, N, _ = tokens.shape
        x = self.token_in(tokens)
        m_tok = self.mask_token.expand(B, N, -1)
        m_view = known_mask.unsqueeze(-1)
        h = m_view * x + (1.0 - m_view) * m_tok + self.pos_embed[:, :N, :]
        h = self.transformer(h)
        return self.norm_out(h)

    def forward_train_loss(
        self,
        tokens_gt: torch.Tensor,
        mask_ratio_min: float = 0.30,
        mask_ratio_max: float = 0.85,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Randomly mask 30%-85% of tokens and compute Diffusion Loss + auxiliary preview MSE."""
        B, N, D = tokens_gt.shape
        device = tokens_gt.device
        known_mask = torch.ones(B, N, device=device)
        for b in range(B):
            r = float(torch.empty(1).uniform_(mask_ratio_min, mask_ratio_max).item())
            num_mask = max(1, int(round(r * N)))
            perm = torch.randperm(N, device=device)[:num_mask]
            known_mask[b, perm] = 0.0

        cond = self.encode_context(tokens_gt, known_mask)
        miss_bool = known_mask < 0.5
        target_miss = tokens_gt[miss_bool]
        cond_miss = cond[miss_bool]

        diff_loss = self.diff_head.compute_loss(target_miss, cond_miss)
        preview_pred = self.preview_head(cond_miss)
        preview_loss = F.mse_loss(preview_pred, target_miss)
        loss = diff_loss + 0.1 * preview_loss
        return loss, {
            "mar_loss": float(loss.item()),
            "diff_loss": float(diff_loss.item()),
            "preview_loss": float(preview_loss.item()),
        }

    def _select_boundary_tokens(self, known_mask: torch.Tensor, num_select: int) -> torch.Tensor:
        """Select missing tokens adjacent to the known boundary (onion-peeling outside-in order)."""
        B, N = known_mask.shape
        G = self.grid_size
        km_2d = known_mask.view(B, 1, G, G)
        # Count known 4-connected neighbors for every missing position
        kernel = torch.tensor([[[[0.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0]]]], device=known_mask.device)
        neighbor_score = F.conv2d(km_2d, kernel, padding=1).view(B, N)
        # Exclude already-known tokens and break ties with tiny random jitter
        score = neighbor_score + 0.05 * torch.rand_like(neighbor_score) - 1e4 * known_mask
        k = min(num_select, int((known_mask < 0.5).sum(dim=1).max().item()))
        topk_idx = score.topk(k, dim=1).indices  # [B, k]
        return topk_idx

    @torch.no_grad()
    def inpaint_tokens(
        self,
        tokens_obs: torch.Tensor,
        known_mask: torch.Tensor,
        num_rounds: int = 16,
        mlp_sample_steps: int = 20,
        vae: Optional[LatentVAEWrapper] = None,
        steerer: Optional[FeynmanKacSteerer] = None,
        num_particles: int = 1,
        resample_every: int = 4,
    ) -> Tuple[torch.Tensor, int, Optional[FKSMCState]]:
        """Native outside-in iterative MAR inpainting with optional FK-SMC particle steering."""
        assert tokens_obs.shape[0] == 1 or num_particles == 1
        if num_particles > 1:
            tokens = tokens_obs.repeat(num_particles, 1, 1).clone()
            km = known_mask.repeat(num_particles, 1).clone()
        else:
            tokens = tokens_obs.clone()
            km = known_mask.clone()

        K, N, D = tokens.shape
        smc_state = FKSMCState() if steerer is not None else None
        total_missing = int((km[0] < 0.5).sum().item())
        nfe = 0

        if total_missing == 0:
            return tokens[:1], nfe, smc_state

        rounds = min(num_rounds, total_missing)
        for r in range(rounds):
            rem = int((km[0] < 0.5).sum().item())
            if rem <= 0:
                break
            step_k = rem if r == rounds - 1 else max(1, math.ceil(rem / (rounds - r)))
            cond = self.encode_context(tokens, km)
            nfe += K

            sel_idx = self._select_boundary_tokens(km, step_k)  # [K, step_k]
            # Gather conditioning vectors for selected positions
            batch_idx = torch.arange(K, device=tokens.device).unsqueeze(1).expand_as(sel_idx)
            sel_cond = cond[batch_idx, sel_idx].reshape(-1, self.embed_dim)
            sampled, _ = self.diff_head.sample(sel_cond, num_steps=mlp_sample_steps, record_traj=False)
            sampled = sampled.view(K, step_k, D)

            tokens[batch_idx, sel_idx] = sampled
            km[batch_idx, sel_idx] = 1.0

            # Intermediate FK-SMC particle resampling in pixel space via fast preview head + VAE decode
            if (
                steerer is not None
                and vae is not None
                and smc_state is not None
                and (r + 1) % resample_every == 0
                and r < rounds - 1
            ):
                preview_tok = km.unsqueeze(-1) * tokens + (1.0 - km.unsqueeze(-1)) * self.preview_head(cond)
                lat = unpatchify_latents(preview_tok, self.grid_size, self.grid_size)
                rgb_preview = vae.decode(lat)
                tokens, extra, _ = steerer.maybe_resample(tokens, rgb_preview, smc_state, extra_tensors=[km])
                if extra is not None:
                    km = extra[0]

        if steerer is not None and vae is not None and num_particles > 1:
            lat = unpatchify_latents(tokens, self.grid_size, self.grid_size)
            rgb_final = vae.decode(lat)
            _, rewards = steerer.select_best(tokens, rgb_final)
            best_idx = int(rewards.argmax().item())
            return tokens[best_idx : best_idx + 1], nfe, smc_state

        return tokens, nfe, smc_state

    def differentiable_preview_inpaint(
        self, tokens_obs: torch.Tensor, known_mask: torch.Tensor, mlp_sample_steps: int = 4
    ) -> torch.Tensor:
        """Differentiable 1-round continuous inpainting for MAR + ArcFace-GAN adversarial training."""
        cond = self.encode_context(tokens_obs, known_mask)
        B, N, D = tokens_obs.shape
        sampled, _ = self.diff_head.sample(
            cond.reshape(-1, self.embed_dim), num_steps=mlp_sample_steps, differentiable=True
        )
        sampled = sampled.view(B, N, D)
        m_view = known_mask.unsqueeze(-1)
        return m_view * tokens_obs + (1.0 - m_view) * sampled
