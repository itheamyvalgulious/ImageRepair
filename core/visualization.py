"""Visualization helpers for report figures:
  1. Multi-method visual comparison grids (Input | GT | Method 1..N)
  2. Multi-seed pixel standard-deviation heatmaps (Q3 stochasticity & GAN mode collapse)
  3. Inference-time scaling curves (FK-SMC particles K=1,2,4,8 across DDPM/Flow/MAR)
  4. Pareto trade-off & Reward Hacking curves (PSNR vs LPIPS vs ArcFace)
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


def _to_np_rgb(t: torch.Tensor) -> np.ndarray:
    t = t.detach().cpu().clamp(-1.0, 1.0)
    if t.ndim == 4:
        t = t[0]
    return ((t.permute(1, 2, 0).numpy() + 1.0) * 0.5).clip(0.0, 1.0)


def save_comparison_grid(
    rows: List[Dict[str, torch.Tensor]],
    col_order: Sequence[str],
    save_path: str | Path,
    title: str = "",
) -> Path:
    """Save a publication-ready comparison grid: each row is one test image, each col is a method."""
    n_rows = len(rows)
    n_cols = len(col_order)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.4 * n_cols, 2.5 * n_rows), squeeze=False)
    for r, row_dict in enumerate(rows):
        for c, col_name in enumerate(col_order):
            ax = axes[r, c]
            ax.imshow(_to_np_rgb(row_dict[col_name]))
            if r == 0:
                ax.set_title(col_name, fontsize=10)
            ax.axis("off")
    if title:
        fig.suptitle(title, fontsize=12, y=0.995)
    plt.tight_layout()
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def save_seed_variance_figure(
    method_to_std_map: Dict[str, torch.Tensor],
    mask: torch.Tensor,
    save_path: str | Path,
    title: str = "8-Seed Pixel Std Heatmap (Diversity vs Mode Collapse)",
) -> Path:
    """Plot per-pixel standard deviation heatmaps across methods side by side."""
    names = list(method_to_std_map.keys())
    n = len(names)
    vmax = max(float(m.max().item()) for m in method_to_std_map.values()) + 1e-6
    fig, axes = plt.subplots(1, n, figsize=(3.0 * n, 3.2), squeeze=False)
    for idx, name in enumerate(names):
        ax = axes[0, idx]
        im = ax.imshow(method_to_std_map[name].detach().cpu().numpy(), cmap="inferno", vmin=0.0, vmax=vmax)
        ax.contour(mask.detach().cpu().squeeze().numpy(), levels=[0.5], colors="cyan", linewidths=0.8)
        ax.set_title(name, fontsize=10)
        ax.axis("off")
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.75, label="Pixel Std across Seeds")
    fig.suptitle(title, fontsize=11)
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def save_scaling_curve(
    ks: Sequence[int],
    backbone_scores: Dict[str, Sequence[float]],
    ylabel: str,
    save_path: str | Path,
    title: str = "FK-SMC Inference-Time Scaling across Architectures",
) -> Path:
    """Plot FK-SMC scaling curve (K particles vs metric) across DDPM, Flow, and MAR."""
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    for name, ys in backbone_scores.items():
        ax.plot(ks, ys, marker="o", linewidth=2.0, label=name)
    ax.set_xlabel("Number of FK-SMC Particles (K)")
    ax.set_ylabel(ylabel)
    ax.set_xticks(list(ks))
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    ax.set_title(title)
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out
