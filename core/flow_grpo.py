"""Stage 2B: Flow-GRPO Online Reinforcement Learning Post-Training.

Implements:
  1. Group rollout (G=8) via ODE-to-SDE conversion with Denoising Reduction
  2. Group-relative advantage normalization: A_i = (R_i - mean(R)) / (std(R) + eps)
  3. PPO-Clip policy update + KL penalty against frozen reference Bridge Flow model
  4. Reward Hacking ablation mode (`kl_beta = 0.0`) for Milestone 4 failure analysis
"""

from __future__ import annotations

import copy
from typing import Dict, Optional

import torch
import torch.nn as nn

from core.bridge_flow import (
    BridgeFlowUNet,
    bridge_flow_sde_step_logprob_and_v,
    sample_bridge_flow_sde_with_trajectory,
)
from core.metrics import InpaintingEvaluator


class FlowGRPOTrainer:
    """Online GRPO trainer for BridgeFlowUNet."""

    def __init__(
        self,
        policy_model: BridgeFlowUNet,
        evaluator: InpaintingEvaluator,
        lr: float = 5e-6,
        group_size: int = 8,
        train_steps: int = 10,
        sde_eta: float = 0.3,
        clip_eps: float = 0.2,
        kl_beta: float = 0.05,
        reward_weights: Optional[Dict[str, float]] = None,
        sub_batch: int = 2,
    ):
        self.policy = policy_model
        self.ref_policy = copy.deepcopy(policy_model).eval()
        for p in self.ref_policy.parameters():
            p.requires_grad_(False)

        self.evaluator = evaluator
        self.group_size = group_size
        self.train_steps = train_steps
        self.sde_eta = sde_eta
        self.clip_eps = clip_eps
        self.kl_beta = kl_beta
        self.reward_weights = reward_weights or {"l1": 1.5, "ssim": 1.0, "lpips": 1.5, "arcface": 1.5, "seam": 1.0}
        self.sub_batch = max(1, sub_batch)
        self.optimizer = torch.optim.AdamW(self.policy.parameters(), lr=lr, weight_decay=1e-4)

    def train_step(
        self,
        y: torch.Tensor,
        mask: torch.Tensor,
        x_gt: torch.Tensor,
        zero_grad: bool = True,
        step_opt: bool = True,
        loss_scale: float = 1.0,
    ) -> Dict[str, float]:
        """Execute one Flow-GRPO group rollout + policy optimization step on a single prompt image."""
        assert y.shape[0] == 1, "Pass single image [1, 3, H, W] for group rollout G."
        G = self.group_size
        y_g = y.repeat(G, 1, 1, 1)
        m_g = mask.repeat(G, 1, 1, 1)
        gt_g = x_gt.repeat(G, 1, 1, 1)

        # 1. Roll out G trajectories under current policy (no_grad)
        self.policy.eval()
        x0_group, traj = sample_bridge_flow_sde_with_trajectory(
            self.policy, y_g, m_g, num_steps=self.train_steps, sde_eta=self.sde_eta
        )

        # 2. Score group with black-box composite reward & compute group-relative advantages
        with torch.no_grad():
            rewards, rw_components = self.evaluator.composite_reward_detailed(
                x0_group, m_g, x_ref=gt_g, weights=self.reward_weights
            )
            adv = (rewards - rewards.mean()) / (rewards.std(unbiased=False) + 1e-6)

        # 3. GRPO clipped surrogate + exact analytical Gaussian KL across recorded SDE steps
        self.policy.train()
        if zero_grad:
            self.optimizer.zero_grad()
        dt = 1.0 / self.train_steps
        total_loss = torch.tensor(0.0, device=y.device)
        total_kl = 0.0
        n_traj = max(len(traj), 1)

        for step_rec in traj:
            z_t = step_rec["z_t"]
            z_next = step_rec["z_next"]
            tau = float(step_rec["tau"])
            old_lp = step_rec["old_log_p"]

            # Reference forward once at full group batch under no_grad (ref policy is frozen;
            # no_grad means no activation memory, so chunking is unnecessary).
            # Skipped entirely when kl_beta == 0 (No-KL ablation branch).
            if self.kl_beta > 0.0:
                with torch.no_grad():
                    _, v_ref_full, step_std = bridge_flow_sde_step_logprob_and_v(
                        self.ref_policy, z_t, z_next, y_g, m_g, tau, dt, self.sde_eta
                    )
            else:
                v_ref_full = torch.zeros_like(z_t)
                step_std = 1.0

            for s in range(0, G, self.sub_batch):
                e = min(s + self.sub_batch, G)
                w_chunk = float(e - s) / float(G)
                v_ref = v_ref_full[s:e]
                new_lp, v_pol, _ = bridge_flow_sde_step_logprob_and_v(
                    self.policy, z_t[s:e], z_next[s:e], y_g[s:e], m_g[s:e], tau, dt, self.sde_eta
                )

                ratio = torch.exp((new_lp - old_lp[s:e]).clamp(-10.0, 10.0))
                adv_c = adv[s:e]
                surr1 = ratio * adv_c
                surr2 = ratio.clamp(1.0 - self.clip_eps, 1.0 + self.clip_eps) * adv_c
                policy_loss = -torch.min(surr1, surr2).mean()

                # Exact analytical Gaussian KL per missing pixel between policy and ref transitions
                missing = (1.0 - m_g[s:e]).float()
                n_miss = (missing.sum(dim=(1, 2, 3)) * z_t.shape[1]).clamp(min=1.0)
                kl = (0.5 * ((dt / step_std) ** 2) * (((v_pol.float() - v_ref.float()) ** 2) * missing).sum(dim=(1, 2, 3)) / n_miss).mean()

                step_loss = (policy_loss + self.kl_beta * kl) * (w_chunk / n_traj) * loss_scale
                step_loss.backward()
                total_loss = total_loss + step_loss.detach()
                total_kl += float(kl.item()) * (w_chunk / n_traj)

        if step_opt:
            nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
            self.optimizer.step()

        rec = {
            "grpo_loss": float(total_loss.item()),
            "reward_mean": float(rewards.mean().item()),
            "reward_max": float(rewards.max().item()),
            "reward_std": float(rewards.std(unbiased=False).item()),
            "kl_div": total_kl,
        }
        # Per-component batch mean and within-group std: the std is what actually
        # drives the group-relative GRPO advantage weighting (reward hacking signal).
        for key, comp in rw_components.items():
            rec[f"rw_{key}_mean"] = float(comp.mean().item())
            rec[f"rw_{key}_std"] = float(comp.std(unbiased=False).item())
        return rec
