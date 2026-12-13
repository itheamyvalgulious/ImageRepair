"""Comprehensive PyTorch end-to-end verification suite for all 3x3 orthogonal modules.

Tests every mathematical and architectural component on CPU with small spatial/channel
dims to verify exact tensor shapes, numerical stability, gradient flow, and no NaN/Inf:
  1. Data splits (strict disjointness) & all 5 stress masks + noisy observation
  2. 4D metrics (PSNR, SSIM, LPIPS, ArcFace CosSim, Seam Error, Seed Variance Map)
  3. OfficialDDPMWrapper (6-ch parsing, Tweedie x0, zero-shot DDPM->Flow velocity)
  4. Zero-shot samplers: Naive, RePaint, PnP-Flow, DAPS, DAPS+FK-SMC, Flow-SDE+FK-SMC
  5. Stage 2A BridgeFlowUNet (brushnet_dual & concat_7ch), CFM loss, Euler ODE, Slerp
  6. Stage 2B Flow-GRPO (normal KL + kl_beta=0.0 Reward Hacking mode)
  7. Paradigm C ArcFace Feature-Space RpGAN + R1/R2 zero-centered gradient penalties
  8. Stage 3 Mini-MAR (patchify/unpatchify, DiffusionLossMLPHead, boundary-first inpaint, MAR-FK-SMC)
  9. Stage 3B MAR-GRPO (end-to-end backprop through both Transformer and MLP Diffusion Head)
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from core.arcface_gan import ArcFaceFeatureDiscriminator, ArcFaceGANTrainer
from core.bridge_flow import (
    BridgeFlowUNet,
    compute_cfm_loss,
    sample_bridge_flow_ode,
    slerp_noise,
)
from core.data_masks import (
    corrupt_observation,
    generate_mask,
    get_deterministic_splits,
)
from core.ddpm_wrapper import OfficialDDPMWrapper, TinyUNet6Ch
from core.fk_smc import FeynmanKacSteerer
from core.flow_grpo import FlowGRPOTrainer
from core.mar_grpo import MARGRPOTrainer
from core.metrics import InpaintingEvaluator, compute_seed_variance_map
from core.mini_mar import (
    LatentVAEWrapper,
    MiniMAR,
    downsample_mask_to_tokens,
    patchify_latents,
    unpatchify_latents,
)
from core.samplers_zero_shot import (
    sample_daps,
    sample_flow_sde_fk_smc,
    sample_naive_replacement,
    sample_pnp_flow,
    sample_repaint,
)


def test_data_and_masks():
    splits = get_deterministic_splits(30000, 28000, 1000, 1000, seed=2026)
    s_tr, s_va, s_te = set(splits["train"]), set(splits["val"]), set(splits["test"])
    assert len(s_tr & s_va) == 0 and len(s_tr & s_te) == 0 and len(s_va & s_te) == 0
    for mtype in ("center_box", "half_face", "free_form", "semantic_eyes_mouth", "noisy_observation"):
        m = generate_mask(mtype, image_size=64, seed=42)
        assert m.shape == (1, 64, 64)
        assert set(m.unique().tolist()).issubset({0.0, 1.0})
        assert 0.05 < m.mean().item() < 0.95, f"Unexpected mask ratio for {mtype}"
    x = torch.randn(1, 3, 64, 64).clamp(-1, 1)
    m = generate_mask("center_box", image_size=64, seed=42).unsqueeze(0)
    y_clean = corrupt_observation(x, m, obs_sigma=0.0)
    y_noisy = corrupt_observation(x, m, obs_sigma=0.10)
    assert torch.allclose(y_clean * (1 - m), torch.zeros_like(y_clean))
    assert (y_noisy - y_clean).abs().max().item() > 0.01
    print("[PASS] test_data_and_masks")


def test_ddpm_and_zero_shot():
    torch.manual_seed(0)
    unet = TinyUNet6Ch(base_ch=16)
    ddpm = OfficialDDPMWrapper(unet, num_timesteps=100, schedule="linear", learn_sigma=True)
    evaluator = InpaintingEvaluator(device="cpu", allow_fallback=True)

    x_gt = torch.randn(1, 3, 64, 64).clamp(-1, 1)
    mask = generate_mask("center_box", image_size=64, seed=1).unsqueeze(0)
    y = corrupt_observation(x_gt, mask, obs_sigma=0.05)

    # 1. Naive
    out_naive, nfe_n = sample_naive_replacement(ddpm, y, mask, num_steps=4)
    assert out_naive.shape == x_gt.shape and nfe_n == 4 and torch.isfinite(out_naive).all()

    # 2. RePaint
    out_rp, nfe_rp = sample_repaint(ddpm, y, mask, num_steps=6, jump_len=2, jump_n_sample=2)
    assert out_rp.shape == x_gt.shape and nfe_rp > 6 and torch.isfinite(out_rp).all()

    # 3. DDPM-to-Flow PnP-Flow
    out_pnp, nfe_pnp = sample_pnp_flow(ddpm.ddpm_as_flow_velocity, y, mask, num_steps=4, obs_sigma=0.05)
    assert out_pnp.shape == x_gt.shape and nfe_pnp == 4 and torch.isfinite(out_pnp).all()

    # 4. DAPS + FK-SMC (K=3 particles)
    steerer = FeynmanKacSteerer(
        reward_fn=lambda imgs: evaluator.composite_reward(imgs, mask.repeat(imgs.shape[0], 1, 1, 1), x_ref=x_gt.repeat(imgs.shape[0], 1, 1, 1)),
        temperature=2.0,
    )
    out_daps, nfe_daps, smc_state = sample_daps(
        ddpm, y, mask, anneal_steps=4, mcmc_steps=5, obs_sigma=0.05, steerer=steerer, num_particles=3, resample_every=2
    )
    assert out_daps.shape == x_gt.shape and nfe_daps == 12 and len(smc_state.ess_history) == 2

    # 5. Metrics + seed variance map
    metrics = evaluator.evaluate_batch(out_daps, x_gt, mask)
    for k, v in metrics.items():
        assert torch.isfinite(v).all(), f"Metric {k} non-finite"
    std_map, summary = compute_seed_variance_map(torch.cat([out_naive, out_rp, out_daps], dim=0))
    assert std_map.shape == (64, 64) and summary["std_mean"] >= 0.0
    print("[PASS] test_ddpm_and_zero_shot")


def test_bridge_flow_grpo_and_gan():
    torch.manual_seed(1)
    evaluator = InpaintingEvaluator(device="cpu", allow_fallback=True)
    x_gt = torch.randn(2, 3, 64, 64).clamp(-1, 1)
    mask = generate_mask("half_face", image_size=64, seed=2).unsqueeze(0).repeat(2, 1, 1, 1)
    y = corrupt_observation(x_gt, mask)

    # Test both arch modes
    for mode in ("brushnet_dual", "concat_7ch"):
        bf = BridgeFlowUNet(TinyUNet6Ch(base_ch=16), arch_mode=mode, cond_ch=16)
        loss, stats = compute_cfm_loss(bf, x_gt, y, mask)
        loss.backward()
        assert torch.isfinite(loss) and stats["cfm_loss"] > 0.0

    # Euler ODE + Slerp + Flow-SDE-FK-SMC
    bf = BridgeFlowUNet(TinyUNet6Ch(base_ch=16), arch_mode="brushnet_dual", cond_ch=16)
    e1, e2 = torch.randn_like(y[:1]), torch.randn_like(y[:1])
    e_mid = slerp_noise(e1, e2, 0.5)
    out_ode, nfe = sample_bridge_flow_ode(bf, y[:1], mask[:1], num_steps=4, eps_init=e_mid)
    assert out_ode.shape == (1, 3, 64, 64) and nfe == 4

    steerer = FeynmanKacSteerer(
        reward_fn=lambda imgs: evaluator.composite_reward(imgs, mask[:1].repeat(imgs.shape[0], 1, 1, 1), x_ref=x_gt[:1].repeat(imgs.shape[0], 1, 1, 1))
    )
    out_fsde, nfe_sde, _ = sample_flow_sde_fk_smc(bf, y[:1], mask[:1], num_steps=4, steerer=steerer, num_particles=3, resample_every=2)
    assert out_fsde.shape == (1, 3, 64, 64) and nfe_sde == 12

    # Flow-GRPO (normal + kl_beta=0.0 ablation)
    for beta in (0.04, 0.0):
        trainer = FlowGRPOTrainer(bf, evaluator, lr=1e-4, group_size=3, train_steps=4, kl_beta=beta)
        res = trainer.train_step(y[:1], mask[:1], x_gt[:1])
        assert all(torch.isfinite(torch.tensor(v)) for v in res.values())

    # ArcFace Feature-Space RpGAN + R1/R2
    disc = ArcFaceFeatureDiscriminator(evaluator.id_encoder, sample_res=64)
    gan_trainer = ArcFaceGANTrainer(bf, disc, lr_g=1e-4, lr_d=1e-4, adv_weight=0.1)

    def fast_flow_fake():
        # Differentiable 2-step Bridge Flow generation for GAN sharpening
        z = mask * y + (1.0 - mask) * torch.randn_like(y)
        for i in range(2):
            t = torch.full((y.shape[0],), 1.0 - 0.5 * i)
            z = z - 0.5 * bf(z, y, mask, t)
            z = mask * y + (1.0 - mask) * z
        return z.clamp(-1.0, 1.0)

    gan_stats = gan_trainer.train_step(
        x_real=x_gt,
        x_fake_fn=fast_flow_fake,
        base_loss_fn=lambda: compute_cfm_loss(bf, x_gt, y, mask)[0],
    )
    assert all(torch.isfinite(torch.tensor(v)) for v in gan_stats.values())
    print("[PASS] test_bridge_flow_grpo_and_gan")


def test_mini_mar_fk_smc_grpo_and_gan():
    torch.manual_seed(2)
    evaluator = InpaintingEvaluator(device="cpu", allow_fallback=True)
    vae = LatentVAEWrapper(device="cpu", allow_fallback=True)

    # 64x64 RGB -> 8x8x4 latent -> 2x2 patchify -> 4x4 = 16 tokens of dim 16
    x_gt = torch.randn(2, 3, 64, 64).clamp(-1, 1)
    mask = generate_mask("center_box", image_size=64, seed=3).unsqueeze(0).repeat(2, 1, 1, 1)
    y = corrupt_observation(x_gt, mask)

    lat_gt = vae.encode(x_gt)
    lat_y = vae.encode(y)
    tok_gt = patchify_latents(lat_gt, patch_size=2)
    tok_y = patchify_latents(lat_y, patch_size=2)
    assert tok_gt.shape == (2, 16, 16)
    assert torch.allclose(unpatchify_latents(tok_gt, 4, 4), lat_gt)

    mar = MiniMAR(
        grid_size=4,
        token_dim=16,
        embed_dim=64,
        depth=2,
        num_heads=4,
        mlp_head_depth=2,
        mlp_head_width=64,
        mlp_diff_steps=20,
    )
    # 1. Supervised MAR Diffusion Loss
    loss, stats = mar.forward_train_loss(tok_gt)
    loss.backward()
    assert torch.isfinite(loss) and stats["mar_loss"] > 0.0

    # 2. Boundary-first inpainting + MAR-FK-SMC
    km = downsample_mask_to_tokens(mask[:1], grid_h=4, grid_w=4)
    steerer = FeynmanKacSteerer(
        reward_fn=lambda imgs: evaluator.composite_reward(imgs, mask[:1].repeat(imgs.shape[0], 1, 1, 1), x_ref=x_gt[:1].repeat(imgs.shape[0], 1, 1, 1))
    )
    tok_out, nfe_mar, smc_state = mar.inpaint_tokens(
        tok_y[:1], km, num_rounds=4, mlp_sample_steps=4, vae=vae, steerer=steerer, num_particles=3, resample_every=2
    )
    assert tok_out.shape == (1, 16, 16) and nfe_mar > 0 and len(smc_state.ess_history) >= 1

    # 3. MAR-GRPO
    mar_grpo = MARGRPOTrainer(
        mar, vae, evaluator, lr=1e-4, group_size=3, inpaint_rounds=3, mlp_sample_steps=4
    )
    grpo_res = mar_grpo.train_step(tok_y[:1], km, mask[:1], x_gt[:1])
    assert all(torch.isfinite(torch.tensor(v)) for v in grpo_res.values())

    # 4. MAR + ArcFace-GAN
    disc = ArcFaceFeatureDiscriminator(evaluator.id_encoder, sample_res=64)
    gan_trainer = ArcFaceGANTrainer(mar, disc, lr_g=1e-4, lr_d=1e-4)
    km_b = downsample_mask_to_tokens(mask, grid_h=4, grid_w=4)

    def mar_fake_rgb():
        tok_pred = mar.differentiable_preview_inpaint(tok_y, km_b, mlp_sample_steps=2)
        return vae.decode(unpatchify_latents(tok_pred, 4, 4))

    gan_res = gan_trainer.train_step(
        x_real=x_gt,
        x_fake_fn=mar_fake_rgb,
        base_loss_fn=lambda: mar.forward_train_loss(tok_gt)[0],
    )
    assert all(torch.isfinite(torch.tensor(v)) for v in gan_res.values())
    print("[PASS] test_mini_mar_fk_smc_grpo_and_gan")


if __name__ == "__main__":
    test_data_and_masks()
    test_ddpm_and_zero_shot()
    test_bridge_flow_grpo_and_gan()
    test_mini_mar_fk_smc_grpo_and_gan()
    print("\nALL 3x3 ORTHOGONAL MODULE TESTS PASSED!")
