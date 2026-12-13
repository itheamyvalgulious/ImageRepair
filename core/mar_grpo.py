"""Stage 3B: MAR-GRPO Online Reinforcement Learning Post-Training.

Applies Group Relative Policy Optimization (GRPO) directly to the Non-Diffusion Mini-MAR
architecture:
  1. Rolls out G=8 complete outside-in latent token trajectories for one masked image
  2. Tracks exact Gaussian log-probabilities along the lightweight DiffusionLossMLPHead chain
  3. Decodes G latent completions via frozen VAE -> scores with unified composite reward
     (LPIPS + ArcFace + Seam Error) -> computes group-relative advantages
  4. Updates BOTH the Bidirectional Transformer (global layout policy) and the MLP Diffusion
     Head (local texture policy) with PPO-Clip + KL regularization against reference MAR.
"""

from __future__ import annotations

import copy
import math
from typing import Dict, List, Optional

import torch
import torch.nn as nn

from core.metrics import InpaintingEvaluator
from core.mini_mar import LatentVAEWrapper, MiniMAR, unpatchify_latents


class MARGRPOTrainer:
    """Online GRPO trainer for MiniMAR."""

    def __init__(
        self,
        policy_mar: MiniMAR,
        vae: LatentVAEWrapper,
        evaluator: InpaintingEvaluator,
        lr: float = 2e-5,
        group_size: int = 8,
        inpaint_rounds: int = 8,
        mlp_sample_steps: int = 10,
        clip_eps: float = 0.2,
        kl_beta: float = 0.04,
        reward_weights: Optional[Dict[str, float]] = None,
    ):
        self.policy = policy_mar
        self.ref_policy = copy.deepcopy(policy_mar).eval()
        for p in self.ref_policy.parameters():
            p.requires_grad_(False)

        self.vae = vae
        self.evaluator = evaluator
        self.group_size = group_size
        self.inpaint_rounds = inpaint_rounds
        self.mlp_sample_steps = mlp_sample_steps
        self.clip_eps = clip_eps
        self.kl_beta = kl_beta
        self.reward_weights = reward_weights or {"lpips": 1.0, "arcface": 1.5, "seam": 0.5}
        self.optimizer = torch.optim.AdamW(self.policy.parameters(), lr=lr, weight_decay=1e-4)

    def train_step(
        self,
        tokens_obs: torch.Tensor,
        known_mask: torch.Tensor,
        pixel_mask: torch.Tensor,
        x_gt: torch.Tensor,
    ) -> Dict[str, float]:
        """Run one MAR-GRPO group rollout + policy update on a single masked image."""
        assert tokens_obs.shape[0] == 1, "Pass single image [1, N, D] for group rollout G."
        G = self.group_size
        device = tokens_obs.device
        tokens = tokens_obs.repeat(G, 1, 1).clone()
        km = known_mask.repeat(G, 1).clone()
        D = tokens.shape[-1]

        # 1. Roll out G trajectories & record (tokens_in, km_in, sel_idx, mlp_traj) per round
        self.policy.eval()
        round_records: List[Dict] = []
        total_missing = int((km[0] < 0.5).sum().item())
        rounds = min(self.inpaint_rounds, max(1, total_missing))

        with torch.no_grad():
            for r in range(rounds):
                rem = int((km[0] < 0.5).sum().item())
                if rem <= 0:
                    break
                step_k = rem if r == rounds - 1 else max(1, math.ceil(rem / (rounds - r)))
                tokens_in = tokens.clone()
                km_in = km.clone()

                cond = self.policy.encode_context(tokens_in, km_in)
                sel_idx = self.policy._select_boundary_tokens(km_in, step_k)  # [G, step_k]
                batch_idx = torch.arange(G, device=device).unsqueeze(1).expand_as(sel_idx)
                sel_cond = cond[batch_idx, sel_idx].reshape(-1, self.policy.embed_dim)

                sampled, mlp_traj = self.policy.diff_head.sample(
                    sel_cond, num_steps=self.mlp_sample_steps, record_traj=True
                )
                tokens[batch_idx, sel_idx] = sampled.view(G, step_k, D)
                km[batch_idx, sel_idx] = 1.0

                round_records.append(
                    {
                        "tokens_in": tokens_in,
                        "km_in": km_in,
                        "sel_idx": sel_idx,
                        "step_k": step_k,
                        "mlp_traj": mlp_traj,
                    }
                )

            # 2. Decode G completions and compute group-relative advantages
            lat = unpatchify_latents(tokens, self.policy.grid_size, self.policy.grid_size)
            rgb_group = self.vae.decode(lat)
            rewards = self.evaluator.composite_reward(
                rgb_group,
                pixel_mask.repeat(G, 1, 1, 1),
                x_ref=x_gt.repeat(G, 1, 1, 1),
                weights=self.reward_weights,
            )
            adv = (rewards - rewards.mean()) / (rewards.std(unbiased=False) + 1e-6)  # [G]

        # 3. Recompute log-probs & KL under policy and ref_policy, backprop through Transformer + MLP head
        self.policy.train()
        self.optimizer.zero_grad()
        total_loss = 0.0
        total_kl = 0.0
        num_updates = max(1, sum(len(rec["mlp_traj"]) for rec in round_records))

        for rec in round_records:
            tokens_in = rec["tokens_in"]
            km_in = rec["km_in"]
            sel_idx = rec["sel_idx"]
            step_k = rec["step_k"]
            batch_idx = torch.arange(G, device=device).unsqueeze(1).expand_as(sel_idx)

            cond_pol = self.policy.encode_context(tokens_in, km_in)
            sel_cond_pol = cond_pol[batch_idx, sel_idx].reshape(-1, self.policy.embed_dim)

            with torch.no_grad():
                cond_ref = self.ref_policy.encode_context(tokens_in, km_in)
                sel_cond_ref = cond_ref[batch_idx, sel_idx].reshape(-1, self.policy.embed_dim)

            round_loss = torch.tensor(0.0, device=device)
            for step_rec in rec["mlp_traj"]:
                z_t = step_rec["z_t"]
                z_prev = step_rec["z_prev"]
                t = step_rec["t"]
                old_lp = step_rec["old_lp"].view(G, step_k).mean(dim=1)  # [G]

                new_lp = self.policy.diff_head.step_log_prob(z_t, z_prev, t, sel_cond_pol).view(G, step_k).mean(dim=1)
                with torch.no_grad():
                    ref_lp = self.ref_policy.diff_head.step_log_prob(z_t, z_prev, t, sel_cond_ref).view(G, step_k).mean(dim=1)

                ratio = torch.exp((new_lp - old_lp).clamp(-10.0, 10.0))
                surr1 = ratio * adv
                surr2 = ratio.clamp(1.0 - self.clip_eps, 1.0 + self.clip_eps) * adv
                pol_loss = -torch.min(surr1, surr2).mean()

                log_diff = (ref_lp - new_lp).clamp(-10.0, 10.0)
                kl = (torch.exp(log_diff) - log_diff - 1.0).mean()

                round_loss = round_loss + (pol_loss + self.kl_beta * kl) / num_updates
                total_kl += float(kl.item()) / num_updates

            round_loss.backward()
            total_loss += float(round_loss.item())

        nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
        self.optimizer.step()

        return {
            "mar_grpo_loss": total_loss,
            "reward_mean": float(rewards.mean().item()),
            "reward_max": float(rewards.max().item()),
            "kl_div": total_kl,
        }
