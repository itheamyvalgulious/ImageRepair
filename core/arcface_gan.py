"""Paradigm C: ArcFace Feature-Space Adversarial Post-Training (RpGAN + R1/R2).

Combines:
  1. Frozen multi-scale FaceIdentityEncoder (ArcFace/FaceNet) feature extractor
  2. Lightweight multi-scale Projection Discriminator heads (supports both unconditional
     identity-manifold mode and conditional reference-ID mode)
  3. Relativistic Pairing GAN Loss (RpGAN) + Zero-Centered R1 & R2 Gradient Penalties
     (R3GAN, NeurIPS 2024 stability recipe)

Works seamlessly with BOTH Bridge Flow (including 4-step fast sharpening) AND Mini-MAR.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from core.metrics import FaceIdentityEncoder


class ScaleDiscriminatorHead(nn.Module):
    """Lightweight discriminator head operating on one frozen ArcFace feature scale."""

    def __init__(self, in_channels: int, hidden: int = 128, cond_dim: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, hidden, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(hidden, hidden, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.logit_proj = nn.Linear(hidden, 1)
        self.id_proj = nn.Linear(cond_dim, hidden)

    def forward(self, feat: torch.Tensor, ref_id_emb: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.net(feat)  # [B, hidden]
        out = self.logit_proj(h).squeeze(-1)  # [B]
        if ref_id_emb is not None:
            # Projection Discriminator inner product for conditional identity verification
            out = out + (h * self.id_proj(ref_id_emb)).sum(dim=-1) / (h.shape[-1] ** 0.5)
        return out


class ArcFaceFeatureDiscriminator(nn.Module):
    """Multi-scale Feature-Space Discriminator anchored on frozen ArcFace features."""

    def __init__(self, id_encoder: FaceIdentityEncoder, sample_res: int = 256):
        super().__init__()
        self.id_encoder = id_encoder
        for p in self.id_encoder.parameters():
            p.requires_grad_(False)

        # Probe channel counts dynamically so it adapts to facenet_vggface2 or CPU fallback
        device = next(id_encoder.parameters()).device
        with torch.no_grad():
            dummy = torch.zeros(1, 3, sample_res, sample_res, device=device)
            feats = self.id_encoder.extract_multiscale_features(dummy)
        self.heads = nn.ModuleList([ScaleDiscriminatorHead(f.shape[1]) for f in feats]).to(device)

    def forward(self, x: torch.Tensor, ref_id_emb: Optional[torch.Tensor] = None) -> torch.Tensor:
        feats = self.id_encoder.extract_multiscale_features(x)
        logits = [head(f, ref_id_emb) for head, f in zip(self.heads, feats)]
        return torch.stack(logits, dim=0).mean(dim=0)  # [B]


def rpgan_discriminator_loss(d_real: torch.Tensor, d_fake: torch.Tensor) -> torch.Tensor:
    """Relativistic Pairing GAN (RpGAN) Discriminator loss: E[softplus(-(D(real) - D(fake)))]."""
    return F.softplus(-(d_real - d_fake)).mean()


def rpgan_generator_loss(d_real: torch.Tensor, d_fake: torch.Tensor) -> torch.Tensor:
    """Relativistic Pairing GAN (RpGAN) Generator loss: E[softplus(-(D(fake) - D(real)))]."""
    return F.softplus(-(d_fake - d_real)).mean()


def zero_centered_grad_penalty(logits: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
    """Zero-centered gradient penalty ||grad_x D(x)||^2 (R1 for real, R2 for fake)."""
    grads = torch.autograd.grad(
        outputs=logits.sum(),
        inputs=inputs,
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]
    return grads.pow(2).flatten(1).sum(dim=1).mean()


class ArcFaceGANTrainer:
    """Adversarial post-trainer compatible with Bridge Flow (fast 4-step) or Mini-MAR."""

    def __init__(
        self,
        generator: nn.Module,
        discriminator: ArcFaceFeatureDiscriminator,
        lr_g: float = 2e-5,
        lr_d: float = 5e-5,
        adv_weight: float = 0.1,
        r1_gamma: float = 1.0,
        r2_gamma: float = 1.0,
        conditional_id: bool = True,
    ):
        self.generator = generator
        self.discriminator = discriminator
        self.adv_weight = adv_weight
        self.r1_gamma = r1_gamma
        self.r2_gamma = r2_gamma
        self.conditional_id = conditional_id

        self.opt_g = torch.optim.AdamW(self.generator.parameters(), lr=lr_g, betas=(0.0, 0.99))
        self.opt_d = torch.optim.AdamW(self.discriminator.heads.parameters(), lr=lr_d, betas=(0.0, 0.99))

    def train_step(
        self,
        x_real: torch.Tensor,
        x_fake_fn,
        base_loss_fn,
        zero_grad: bool = True,
        step_opt: bool = True,
        loss_scale: float = 1.0,
        aux_fake_loss_fn=None,
    ) -> Dict[str, float]:
        """Run 1 alternating D + G step with RpGAN + R1/R2 regularization and optional pixel/perceptual loss on x_fake."""
        with torch.no_grad():
            ref_emb = self.discriminator.id_encoder.extract_embedding(x_real) if self.conditional_id else None

        # --- 1. Discriminator Update (RpGAN + R1 + R2) ---
        if zero_grad:
            self.opt_d.zero_grad()
        x_real_req = x_real.detach().requires_grad_(True)
        with torch.no_grad():
            x_fake_det = x_fake_fn().detach()
        x_fake_req = x_fake_det.requires_grad_(True)

        d_real = self.discriminator(x_real_req, ref_emb)
        d_fake = self.discriminator(x_fake_req, ref_emb)
        loss_d_adv = rpgan_discriminator_loss(d_real, d_fake)
        r1 = zero_centered_grad_penalty(d_real, x_real_req)
        r2 = zero_centered_grad_penalty(d_fake, x_fake_req)
        loss_d = loss_d_adv + 0.5 * self.r1_gamma * r1 + 0.5 * self.r2_gamma * r2
        (loss_scale * loss_d).backward()
        if step_opt:
            nn.utils.clip_grad_norm_(self.discriminator.heads.parameters(), 1.0)
            self.opt_d.step()

        # --- 2. Generator Update (RpGAN + Aux x_fake Losses + Base CFM Anchor) ---
        if zero_grad:
            self.opt_g.zero_grad()
        x_fake = x_fake_fn()
        with torch.no_grad():
            d_real_g = self.discriminator(x_real.detach(), ref_emb)
        d_fake_g = self.discriminator(x_fake, ref_emb)
        loss_g_adv = rpgan_generator_loss(d_real_g, d_fake_g)
        g_fake_total = self.adv_weight * loss_g_adv
        aux_val = 0.0
        if aux_fake_loss_fn is not None:
            loss_aux = aux_fake_loss_fn(x_fake)
            aux_val = float(loss_aux.item())
            g_fake_total = g_fake_total + loss_aux
        (loss_scale * g_fake_total).backward()
        del x_fake, d_fake_g

        loss_base = base_loss_fn()
        (loss_scale * loss_base).backward()
        if step_opt:
            nn.utils.clip_grad_norm_(self.generator.parameters(), 1.0)
            self.opt_g.step()

        loss_g_val = float(loss_base.item()) + float(self.adv_weight * loss_g_adv.item()) + aux_val
        return {
            "d_loss": float(loss_d.item()),
            "d_adv": float(loss_d_adv.item()),
            "r1": float(r1.item()),
            "r2": float(r2.item()),
            "g_loss": loss_g_val,
            "g_adv": float(loss_g_adv.item()),
            "base_loss": float(loss_base.item()),
            "aux_loss": aux_val,
        }
