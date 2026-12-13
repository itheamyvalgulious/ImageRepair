"""4D Inpainting Evaluation Suite:
  1. Pixel Fidelity   : PSNR, SSIM
  2. Perceptual Sharp : LPIPS (Alex/VGG)
  3. Identity Match   : ArcFace / InceptionResnetV1 cosine similarity
  4. Seam & Diversity : Boundary 2px gradient discontinuity (Seam Error) + multi-seed pixel std heatmap
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_psnr(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Compute per-image PSNR (dB) for tensors in [-1, 1], shape [B, 3, H, W]."""
    p01 = (pred.clamp(-1.0, 1.0) + 1.0) * 0.5
    t01 = (target.clamp(-1.0, 1.0) + 1.0) * 0.5
    mse = F.mse_loss(p01, t01, reduction="none").mean(dim=(1, 2, 3)).clamp(min=1e-10)
    return -10.0 * torch.log10(mse)


def compute_ssim(
    pred: torch.Tensor, target: torch.Tensor, window_size: int = 11
) -> torch.Tensor:
    """Differentiable per-image SSIM for tensors in [-1, 1], shape [B, 3, H, W]."""
    p01 = (pred.clamp(-1.0, 1.0) + 1.0) * 0.5
    t01 = (target.clamp(-1.0, 1.0) + 1.0) * 0.5
    C = p01.shape[1]
    coords = torch.arange(window_size, dtype=p01.dtype, device=p01.device) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * 1.5 ** 2))
    g = g / g.sum()
    kernel = (g[:, None] * g[None, :]).expand(C, 1, window_size, window_size).contiguous()
    pad = window_size // 2

    mu1 = F.conv2d(p01, kernel, padding=pad, groups=C)
    mu2 = F.conv2d(t01, kernel, padding=pad, groups=C)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2

    sigma1_sq = F.conv2d(p01 * p01, kernel, padding=pad, groups=C) - mu1_sq
    sigma2_sq = F.conv2d(t01 * t01, kernel, padding=pad, groups=C) - mu2_sq
    sigma12 = F.conv2d(p01 * t01, kernel, padding=pad, groups=C) - mu1_mu2

    C1, C2 = 0.01 ** 2, 0.03 ** 2
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / (
        (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
    )
    return ssim_map.mean(dim=(1, 2, 3))


def compute_seam_error(pred: torch.Tensor, mask: torch.Tensor, band_px: int = 2) -> torch.Tensor:
    """Measure boundary seam discontinuity across the 2px ring straddling mask boundary.

    Args:
        pred: [B, 3, H, W] in [-1, 1]
        mask: [B, 1, H, W] with 1=known, 0=missing
    Returns:
        [B] mean absolute spatial gradient jump along the mask boundary (lower is smoother).
    """
    k = 2 * band_px + 1
    dilated_known = F.max_pool2d(mask, kernel_size=k, stride=1, padding=band_px)
    eroded_known = 1.0 - F.max_pool2d(1.0 - mask, kernel_size=k, stride=1, padding=band_px)
    ring = (dilated_known - eroded_known).clamp(0.0, 1.0)  # [B, 1, H, W]

    gx = (pred[:, :, :, 1:] - pred[:, :, :, :-1]).abs().mean(dim=1, keepdim=True)
    gy = (pred[:, :, 1:, :] - pred[:, :, :-1, :]).abs().mean(dim=1, keepdim=True)
    gx = F.pad(gx, (0, 1, 0, 0))
    gy = F.pad(gy, (0, 0, 0, 1))
    grad_mag = 0.5 * (gx + gy)

    ring_sum = ring.sum(dim=(1, 2, 3)).clamp(min=1.0)
    return (grad_mag * ring).sum(dim=(1, 2, 3)) / ring_sum


def compute_seed_variance_map(samples: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute per-pixel standard deviation heatmap across K stochastic seeds.

    Args:
        samples: [K, 3, H, W] in [-1, 1]
    Returns:
        std_map: [H, W] mean channel-wise std across seeds
        summary: dict with global mean/max std
    """
    std_map = samples.std(dim=0).mean(dim=0)  # [H, W]
    return std_map, {
        "std_mean": float(std_map.mean().item()),
        "std_max": float(std_map.max().item()),
    }


class FaceIdentityEncoder(nn.Module):
    """Unified Face Identity & Multi-Scale Feature Extractor (ArcFace / FaceNet).

    Uses facenet-pytorch InceptionResnetV1(pretrained='vggface2') when installed
    (downloads automatically on Colab); falls back to a deterministic lightweight
    ConvNet for offline CPU unit tests.
    """

    def __init__(self, device: str = "cpu", allow_fallback: bool = True):
        super().__init__()
        self.device = device
        self.backend = "fallback"
        try:
            from facenet_pytorch import InceptionResnetV1

            self.net = InceptionResnetV1(pretrained="vggface2").eval().to(device)
            for p in self.net.parameters():
                p.requires_grad_(False)
            self.backend = "facenet_vggface2"
        except Exception:
            if not allow_fallback:
                raise
            # Lightweight deterministic multi-scale backbone for CPU unit tests
            self.net = nn.Sequential(
                nn.Conv2d(3, 32, 3, stride=2, padding=1),
                nn.ReLU(),
                nn.Conv2d(32, 64, 3, stride=2, padding=1),
                nn.ReLU(),
                nn.Conv2d(64, 128, 3, stride=2, padding=1),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(128, 512),
            ).eval().to(device)
            for p in self.net.parameters():
                p.requires_grad_(False)

    def extract_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """Return L2-normalized 512-d identity embedding for x in [-1, 1]."""
        x_in = F.interpolate(x.clamp(-1.0, 1.0), size=(160, 160), mode="bilinear", align_corners=False)
        emb = self.net(x_in)
        return F.normalize(emb, dim=-1)

    def extract_multiscale_features(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Extract 3 multi-scale intermediate feature maps for Feature-Space ArcFace-GAN."""
        x_in = F.interpolate(x.clamp(-1.0, 1.0), size=(160, 160), mode="bilinear", align_corners=False)
        feats: List[torch.Tensor] = []
        if self.backend == "facenet_vggface2":
            h = self.net.conv2d_1a(x_in)
            h = self.net.conv2d_2a(h)
            h = self.net.conv2d_2b(h)
            feats.append(h)  # shallow texture/seam features
            h = self.net.maxpool_3a(h)
            h = self.net.conv2d_3b(h)
            h = self.net.conv2d_4a(h)
            h = self.net.conv2d_4b(h)
            h = self.net.repeat_1(h)
            feats.append(h)  # mid-level facial structure
            h = self.net.mixed_6a(h)
            h = self.net.repeat_2(h)
            h = self.net.mixed_7a(h)
            h = self.net.repeat_3(h)
            h = self.net.block8(h)
            feats.append(h)  # deep identity semantics
        else:
            h = x_in
            for idx, layer in enumerate(self.net):
                h = layer(h)
                if idx in (1, 3, 5):
                    feats.append(h)
        return feats

    def cosine_similarity(self, pred: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        """Per-image identity cosine similarity in [-1, 1]."""
        return (self.extract_embedding(pred) * self.extract_embedding(ref)).sum(dim=-1)


class InpaintingEvaluator(nn.Module):
    """Unified 4D Evaluator + Differentiable/Black-Box Composite Reward Function."""

    def __init__(self, device: str = "cpu", allow_fallback: bool = True):
        super().__init__()
        self.device = device
        self.id_encoder = FaceIdentityEncoder(device=device, allow_fallback=allow_fallback)
        self.lpips_fn = None
        try:
            import lpips

            self.lpips_fn = lpips.LPIPS(net="alex").eval().to(device)
            for p in self.lpips_fn.parameters():
                p.requires_grad_(False)
        except Exception:
            if not allow_fallback:
                raise

    def compute_lpips_diff(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Differentiable LPIPS (AlexNet) or multi-scale L1 fallback for generator training."""
        if self.lpips_fn is not None:
            return self.lpips_fn(pred.clamp(-1.0, 1.0), target.clamp(-1.0, 1.0)).view(-1)
        p_s = F.avg_pool2d(pred, 4)
        t_s = F.avg_pool2d(target, 4)
        return 0.5 * (pred - target).abs().mean(dim=(1, 2, 3)) + 0.5 * (p_s - t_s).abs().mean(dim=(1, 2, 3))

    @torch.no_grad()
    def compute_lpips(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.compute_lpips_diff(pred, target)

    @torch.no_grad()
    def evaluate_batch(
        self,
        pred: torch.Tensor,
        x_gt: torch.Tensor,
        mask: torch.Tensor,
        ref_id: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        pred_f = pred.float()
        x_gt_f = x_gt.float()
        mask_f = mask.float()
        ref = x_gt_f if ref_id is None else ref_id.float()
        return {
            "psnr": compute_psnr(pred_f, x_gt_f),
            "ssim": compute_ssim(pred_f, x_gt_f),
            "lpips": self.compute_lpips(pred_f, x_gt_f),
            "arcface": self.id_encoder.cosine_similarity(pred_f, ref),
            "seam": compute_seam_error(pred_f, mask_f),
        }

    @torch.no_grad()
    def composite_reward_detailed(
        self,
        pred: torch.Tensor,
        mask: torch.Tensor,
        x_ref: Optional[torch.Tensor] = None,
        weights: Optional[Dict[str, float]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Composite reward plus per-component batch means and within-group stds.

        Returns:
            reward: [B] total weighted reward (identical to composite_reward)
            components: dict of weighted component tensors [B] keyed by
                l1_term / ssim / lpips_term / arcface / seam_term (weighted, as they
                enter the total). Means/stds across the batch reveal which term
                dominates the group-relative GRPO advantage weighting.
        """
        w = weights or {"l1": 1.5, "ssim": 1.0, "lpips": 1.5, "arcface": 1.5, "seam": 1.0}
        pred_f = pred.float()
        mask_f = mask.float()
        seam = compute_seam_error(pred_f, mask_f)
        components: Dict[str, torch.Tensor] = {"seam_term": -w.get("seam", 1.0) * seam}
        reward = components["seam_term"].clone()
        if x_ref is not None:
            ref_f = x_ref.float()
            missing = 1.0 - mask_f
            n_miss = (missing.sum(dim=(1, 2, 3)) * pred_f.shape[1]).clamp(min=1.0)
            masked_l1 = ((pred_f - ref_f).abs() * missing).sum(dim=(1, 2, 3)) / n_miss
            global_l1 = (pred_f - ref_f).abs().mean(dim=(1, 2, 3))
            l1_term = 1.0 - (0.5 * global_l1 + 0.5 * masked_l1)
            ssim_val = compute_ssim(pred_f, ref_f)
            lp = self.compute_lpips(pred_f, ref_f)
            id_sim = self.id_encoder.cosine_similarity(pred_f, ref_f)
            components["l1_term"] = w.get("l1", 1.5) * l1_term
            components["ssim"] = w.get("ssim", 1.0) * ssim_val
            components["lpips_term"] = w.get("lpips", 1.5) * (1.0 - lp)
            components["arcface"] = w.get("arcface", 1.5) * id_sim
            for key in ("l1_term", "ssim", "lpips_term", "arcface"):
                reward = reward + components[key]
        return reward, components

    @torch.no_grad()
    def composite_reward(
        self,
        pred: torch.Tensor,
        mask: torch.Tensor,
        x_ref: Optional[torch.Tensor] = None,
        weights: Optional[Dict[str, float]] = None,
    ) -> torch.Tensor:
        """Black-box scalar reward used by FK-SMC, Flow-GRPO, and MAR-GRPO."""
        reward, _ = self.composite_reward_detailed(pred, mask, x_ref=x_ref, weights=weights)
        return reward
