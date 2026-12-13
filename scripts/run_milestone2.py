"""Milestone 2 Runner: Bridge Flow Fine-Tuning + 3-Paradigm Comparison on Flow Backbone.

Executes:
  - Stage 2A: Fine-tune BridgeFlowUNet (BrushNet dual-branch) with Conditional Flow Matching
  - Paradigm A (Zero-Shot Inference Scaling): Flow-SDE + FK-SMC (K = 1, 2, 4, 8)
  - Paradigm B (Online RL): Flow-GRPO (standard kl_beta=0.04 + kl_beta=0.0 Reward Hacking ablation)
  - Paradigm C (Adversarial): Flow + ArcFace Feature-Space RpGAN (4-step fast sharpening)
Saves checkpoints, quantitative JSON metrics, 8-seed variance heatmaps (GRPO vs GAN diversity),
and visual grids.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch.utils.checkpoint import checkpoint as torch_ckpt
from torch.utils.data import DataLoader

from configs.config import ProjectConfig
from core.arcface_gan import ArcFaceFeatureDiscriminator, ArcFaceGANTrainer
from core.bridge_flow import (
    BridgeFlowUNet,
    compute_cfm_loss,
    sample_bridge_flow_ode,
)
from core.data_masks import (
    CelebAHQInpaintDataset,
    corrupt_observation,
    generate_mask,
    get_deterministic_splits,
)
from core.ddpm_wrapper import (
    TinyUNet6Ch,
    download_official_celeba_ckpt,
    load_official_guided_diffusion_unet,
)
from core.fk_smc import FeynmanKacSteerer
from core.flow_grpo import FlowGRPOTrainer
from core.metrics import InpaintingEvaluator, compute_seam_error, compute_seed_variance_map
from core.samplers_zero_shot import sample_flow_sde_fk_smc
from core.visualization import save_comparison_grid, save_seed_variance_figure


def atomic_save(obj, path) -> None:
    """torch.save via tmp-file + os.replace: the final path is never partially written,
    so concurrent rsync backups can never capture a truncated checkpoint."""
    path = str(path)
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--smoke", action="store_true", help="Fast CPU smoke run")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--grpo-iters", type=int, default=300)
    parser.add_argument("--gan-iters", type=int, default=1000)
    parser.add_argument("--micro-batch", type=int, default=0, help="0=auto (8 if >=36GB VRAM else 4)")
    parser.add_argument("--only-stage", choices=["all", "2a", "2b_kl", "2b_nokl", "2c", "eval"], default="all")
    parser.add_argument("--no-bf16", action="store_true")
    args = parser.parse_args()

    cfg = ProjectConfig()
    device = args.device
    if str(device).startswith("cuda"):
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    evaluator = InpaintingEvaluator(device=device, allow_fallback=args.smoke)
    use_bf16 = (not args.no_bf16) and str(device).startswith("cuda") and torch.cuda.is_bf16_supported() and (torch.cuda.get_device_capability(0)[0] >= 8)
    use_fp16 = (not args.no_bf16) and str(device).startswith("cuda") and (not use_bf16) and (not args.smoke)
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    amp_ctx = lambda: torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(use_bf16 or use_fp16))
    bf16_ctx = lambda: torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    if args.smoke:
        base_unet = TinyUNet6Ch(16).to(device)
        train_imgs = torch.randn(8, 3, 64, 64).clamp(-1, 1)
        test_imgs = torch.randn(4, 3, 64, 64).clamp(-1, 1)
        img_size = 64
        epochs, grpo_iters, gan_iters = 2, 3, 3
        eval_steps = 4
    else:
        from datasets import load_dataset

        total_vram_gb = (torch.cuda.get_device_properties(0).total_memory / 1e9) if str(device).startswith("cuda") else 0.0
        use_ckpt_2a = total_vram_gb < 70.0
        ckpt = download_official_celeba_ckpt(cfg.ddpm.checkpoint_path, cfg.ddpm.gdrive_file_id)
        ddpm_wrap = load_official_guided_diffusion_unet(str(ckpt), device=device, use_checkpoint=use_ckpt_2a)
        base_unet = ddpm_wrap.unet
        for p in base_unet.parameters():
            p.requires_grad_(True)
        try:
            hf_ds = load_dataset(cfg.data.hf_dataset, split="train+validation")
        except ValueError:
            hf_ds = load_dataset(cfg.data.hf_dataset, split="train")
        splits = get_deterministic_splits(len(hf_ds), cfg.data.train_size, cfg.data.val_size, cfg.data.test_size, cfg.data.split_seed)
        train_ds = CelebAHQInpaintDataset(hf_ds, splits["train"], image_size=cfg.data.image_size, mask_type=None)
        test_ds = CelebAHQInpaintDataset(hf_ds, splits["test"][:50], image_size=cfg.data.image_size, mask_type="half_face", deterministic_mask=True)
        auto_bs = 8 if total_vram_gb >= 36.0 else 4
        req_bs = args.micro_batch if args.micro_batch > 0 else auto_bs
        micro_bs = min(req_bs, cfg.stage2.batch_size)
        grad_accum = max(1, cfg.stage2.batch_size // micro_bs)
        print(f"[M2] vram={total_vram_gb:.1f}GB micro_bs={micro_bs} grad_accum={grad_accum} use_checkpoint_2a={use_ckpt_2a}", flush=True)
        train_loader = DataLoader(
            train_ds, batch_size=micro_bs, shuffle=True, num_workers=4,
            pin_memory=True, persistent_workers=True, drop_last=True,
        )
        img_size = cfg.data.image_size
        epochs, grpo_iters, gan_iters = args.epochs, args.grpo_iters, args.gan_iters
        eval_steps = cfg.stage2.euler_steps

    # --- Stage 2A: Bridge Flow CFM Fine-Tuning ---
    Path(cfg.checkpoints_dir).mkdir(parents=True, exist_ok=True)
    s2a_ckpt = Path(cfg.checkpoints_dir) / "bridge_flow_s2a.pt"
    s2a_resume = Path(cfg.checkpoints_dir) / "bridge_flow_s2a_resume.pt"
    bf_model = BridgeFlowUNet(base_unet, arch_mode=cfg.stage2.arch_mode).to(device)
    if s2a_ckpt.exists() and not args.smoke:
        bf_model.load_state_dict(torch.load(s2a_ckpt, map_location=device, weights_only=True))
        print(f"[M2-2A] Loaded existing checkpoint {s2a_ckpt}")
    else:
        opt = torch.optim.AdamW(bf_model.parameters(), lr=cfg.stage2.lr, weight_decay=1e-4, fused=str(device).startswith("cuda"))
        start_ep = 0
        if s2a_resume.exists() and not args.smoke:
            ck = torch.load(s2a_resume, map_location=device, weights_only=False)
            bf_model.load_state_dict(ck["model"])
            if "opt" in ck:
                opt.load_state_dict(ck["opt"])
            if "scaler" in ck and use_fp16:
                scaler.load_state_dict(ck["scaler"])
            start_ep = int(ck["epoch"])
            print(f"[M2-2A] Resumed from {s2a_resume} at epoch {start_ep}/{epochs}")
        bf_model.train()
        for ep in range(start_ep, epochs):
            ep_loss, ep_steps = 0.0, 0
            if args.smoke:
                m = generate_mask("half_face", image_size=img_size, seed=ep).unsqueeze(0).repeat(4, 1, 1, 1).to(device)
                x0 = train_imgs[:4].to(device)
                y = corrupt_observation(x0, m)
                opt.zero_grad()
                with amp_ctx():
                    loss, _ = compute_cfm_loss(bf_model, x0, y, m, cfg.stage2.mask_loss_weight)
                loss.backward()
                opt.step()
                ep_loss += float(loss.item()); ep_steps += 1
            else:
                opt.zero_grad()
                for step_i, batch in enumerate(train_loader):
                    x0 = batch["x_gt"].to(device, non_blocking=True)
                    m = batch["mask"].to(device, non_blocking=True)
                    y = batch["y"].to(device, non_blocking=True)
                    with amp_ctx():
                        loss, _ = compute_cfm_loss(bf_model, x0, y, m, cfg.stage2.mask_loss_weight)
                    scaler.scale(loss / grad_accum).backward()
                    ep_loss += float(loss.item()); ep_steps += 1
                    if (step_i + 1) % grad_accum == 0 or (step_i + 1) == len(train_loader):
                        scaler.unscale_(opt)
                        torch.nn.utils.clip_grad_norm_(bf_model.parameters(), 1.0)
                        scaler.step(opt)
                        scaler.update()
                        opt.zero_grad()
                    if (step_i + 1) % 1000 == 0:
                        print(f"[M2-2A] epoch={ep+1}/{epochs} step={step_i+1}/{len(train_loader)} cfm_loss={ep_loss/ep_steps:.5f}", flush=True)
            print(f"[M2-2A] epoch={ep+1}/{epochs} cfm_loss={ep_loss/max(1,ep_steps):.5f}", flush=True)
            if not args.smoke:
                atomic_save({"epoch": ep + 1, "model": bf_model.state_dict()}, s2a_resume)
        atomic_save(bf_model.state_dict(), s2a_ckpt)

    # Enable ResBlock+Attention checkpointing and offload base model to CPU for Stage 2B/2C.
    # IR_NO_CKPT=1 disables recompute (for A100 runs of GRPO where activation memory fits
    # and recompute would waste ~33% of the compute budget).
    _no_ckpt = os.environ.get("IR_NO_CKPT", "0") == "1"
    for mod in bf_model.modules():
        if hasattr(mod, "use_checkpoint"):
            mod.use_checkpoint = not _no_ckpt
    bf_model.cpu()
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()

    if args.only_stage == "2a":
        print("[M2] Finished Stage 2A (--only-stage=2a)", flush=True)
        return

    # --- Stage 2B: Flow-GRPO (Standard KL + No-KL Reward Hacking Ablation) ---
    grpo_ckpt = Path(cfg.checkpoints_dir) / "bridge_flow_grpo.pt"
    grpo_resume = Path(cfg.checkpoints_dir) / "bridge_flow_grpo_resume.pt"
    hack_ckpt = Path(cfg.checkpoints_dir) / "bridge_flow_grpo_nokl.pt"
    hack_resume = Path(cfg.checkpoints_dir) / "bridge_flow_grpo_nokl_resume.pt"
    grpo_history, hack_history = [], []

    bf_grpo = copy.deepcopy(bf_model)
    if args.only_stage in ("all", "2b_kl", "eval"):
        bf_grpo.to(device)
        if grpo_ckpt.exists() and not args.smoke:
            bf_grpo.load_state_dict(torch.load(grpo_ckpt, map_location=device, weights_only=True))
            print(f"[M2-2B] Loaded existing checkpoint {grpo_ckpt}")
        elif args.only_stage in ("all", "2b_kl"):
            grpo_trainer = FlowGRPOTrainer(
                bf_grpo, evaluator,
                lr=cfg.stage2.grpo_lr,
                group_size=4 if args.smoke else cfg.stage2.grpo_group_size,
                train_steps=4 if args.smoke else cfg.stage2.grpo_train_steps,
                sde_eta=cfg.stage2.grpo_sde_eta,
                kl_beta=cfg.stage2.grpo_kl_beta,
                reward_weights=cfg.stage2.reward_weights,
                sub_batch=1 if args.smoke else int(os.environ.get("IR_GRPO_SUB_BATCH", "4")),
            )
            start_it = 0
            if grpo_resume.exists() and not args.smoke:
                ck = torch.load(grpo_resume, map_location=device, weights_only=False)
                bf_grpo.load_state_dict(ck["model"])
                grpo_trainer.optimizer.load_state_dict(ck["opt"])
                grpo_history = ck.get("history", [])
                start_it = int(ck["it"])
                print(f"[M2-2B-KL] Resumed from {grpo_resume} at it {start_it}/{grpo_iters}")
            prompt_batch = 1 if args.smoke else 4
            for it in range(start_it, grpo_iters):
                if args.smoke:
                    x0 = train_imgs[it % len(train_imgs) : it % len(train_imgs) + 1].to(device)
                    m = generate_mask("half_face", image_size=img_size, seed=100 + it).unsqueeze(0).to(device)
                    y = corrupt_observation(x0, m)
                    with bf16_ctx():
                        rec = grpo_trainer.train_step(y, m, x0)
                else:
                    rec_acc = {}
                    for pi in range(prompt_batch):
                        item = train_ds[(it * prompt_batch + pi) % len(train_ds)]
                        x0, m, y = item["x_gt"].unsqueeze(0).to(device), item["mask"].unsqueeze(0).to(device), item["y"].unsqueeze(0).to(device)
                        with bf16_ctx():
                            prec = grpo_trainer.train_step(
                                y, m, x0,
                                zero_grad=(pi == 0),
                                step_opt=(pi == prompt_batch - 1),
                                loss_scale=1.0 / prompt_batch,
                            )
                        for k, v in prec.items():
                            rec_acc[k] = rec_acc.get(k, 0.0) + v / prompt_batch
                    rec = rec_acc
                grpo_history.append(rec)
                if (it + 1) % 10 == 0 or it == 0:
                    rg = lambda k: rec.get(k, 0.0)  # noqa: E731
                    rw_str = " ".join(
                        f"{n}={rg(f'rw_{k}_mean'):.3f}±{rg(f'rw_{k}_std'):.3f}"
                        for n, k in (("l1", "l1_term"), ("ssim", "ssim"), ("lpips", "lpips_term"), ("id", "arcface"), ("seam", "seam_term"))
                    )
                    print(f"[M2-2B-KL] it={it+1}/{grpo_iters} loss={rec['grpo_loss']:.4f} rew={rec['reward_mean']:.4f}±{rg('reward_std'):.4f} max={rec['reward_max']:.4f} kl={rec['kl_div']:.4f} | {rw_str}", flush=True)
                if not args.smoke and (it + 1) % 25 == 0:
                    atomic_save({"it": it + 1, "model": bf_grpo.state_dict(), "opt": grpo_trainer.optimizer.state_dict(), "history": grpo_history[-20:]}, grpo_resume)
            atomic_save(bf_grpo.state_dict(), grpo_ckpt)
            del grpo_trainer
        bf_grpo.cpu()
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()

    bf_grpo_hack = copy.deepcopy(bf_model)
    if args.only_stage in ("all", "2b_nokl", "eval"):
        bf_grpo_hack.to(device)
        if hack_ckpt.exists() and not args.smoke:
            bf_grpo_hack.load_state_dict(torch.load(hack_ckpt, map_location=device, weights_only=True))
            print(f"[M2-2B-NoKL] Loaded existing checkpoint {hack_ckpt}")
        elif args.only_stage in ("all", "2b_nokl"):
            hack_trainer = FlowGRPOTrainer(
                bf_grpo_hack, evaluator,
                lr=cfg.stage2.grpo_lr,
                group_size=4 if args.smoke else cfg.stage2.grpo_group_size,
                train_steps=4 if args.smoke else cfg.stage2.grpo_train_steps,
                sde_eta=cfg.stage2.grpo_sde_eta,
                kl_beta=0.0,
                reward_weights=cfg.stage2.reward_weights,
                sub_batch=1 if args.smoke else int(os.environ.get("IR_GRPO_SUB_BATCH", "4")),
            )
            start_it = 0
            if hack_resume.exists() and not args.smoke:
                ck = torch.load(hack_resume, map_location=device, weights_only=False)
                bf_grpo_hack.load_state_dict(ck["model"])
                hack_trainer.optimizer.load_state_dict(ck["opt"])
                hack_history = ck.get("history", [])
                start_it = int(ck["it"])
                print(f"[M2-2B-NoKL] Resumed from {hack_resume} at it {start_it}/{grpo_iters}")
            prompt_batch = 1 if args.smoke else 4
            for it in range(start_it, grpo_iters):
                if args.smoke:
                    x0 = train_imgs[it % len(train_imgs) : it % len(train_imgs) + 1].to(device)
                    m = generate_mask("half_face", image_size=img_size, seed=100 + it).unsqueeze(0).to(device)
                    y = corrupt_observation(x0, m)
                    with bf16_ctx():
                        rec = hack_trainer.train_step(y, m, x0)
                else:
                    rec_acc = {}
                    for pi in range(prompt_batch):
                        item = train_ds[(it * prompt_batch + pi) % len(train_ds)]
                        x0, m, y = item["x_gt"].unsqueeze(0).to(device), item["mask"].unsqueeze(0).to(device), item["y"].unsqueeze(0).to(device)
                        with bf16_ctx():
                            prec = hack_trainer.train_step(
                                y, m, x0,
                                zero_grad=(pi == 0),
                                step_opt=(pi == prompt_batch - 1),
                                loss_scale=1.0 / prompt_batch,
                            )
                        for k, v in prec.items():
                            rec_acc[k] = rec_acc.get(k, 0.0) + v / prompt_batch
                    rec = rec_acc
                hack_history.append(rec)
                if (it + 1) % 10 == 0 or it == 0:
                    rg = lambda k: rec.get(k, 0.0)  # noqa: E731
                    rw_str = " ".join(
                        f"{n}={rg(f'rw_{k}_mean'):.3f}±{rg(f'rw_{k}_std'):.3f}"
                        for n, k in (("l1", "l1_term"), ("ssim", "ssim"), ("lpips", "lpips_term"), ("id", "arcface"), ("seam", "seam_term"))
                    )
                    print(f"[M2-2B-NoKL] it={it+1}/{grpo_iters} loss={rec['grpo_loss']:.4f} rew={rec['reward_mean']:.4f}±{rg('reward_std'):.4f} max={rec['reward_max']:.4f} | {rw_str}", flush=True)
                if not args.smoke and (it + 1) % 25 == 0:
                    atomic_save({"it": it + 1, "model": bf_grpo_hack.state_dict(), "opt": hack_trainer.optimizer.state_dict(), "history": hack_history[-20:]}, hack_resume)
            atomic_save(bf_grpo_hack.state_dict(), hack_ckpt)
            del hack_trainer
        bf_grpo_hack.cpu()
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()

    # --- Stage 2C: Flow + ArcFace Feature-Space RpGAN (4-step fast sharpening) ---
    gan_ckpt = Path(cfg.checkpoints_dir) / "bridge_flow_arcface_gan.pt"
    gan_resume = Path(cfg.checkpoints_dir) / "bridge_flow_arcface_gan_resume.pt"
    bf_gan = copy.deepcopy(bf_model)
    fast_steps = 2 if args.smoke else cfg.stage2.gan_fast_steps
    gan_history = []
    if args.only_stage in ("all", "2c", "eval"):
        bf_gan.to(device)
        if gan_ckpt.exists() and not args.smoke:
            bf_gan.load_state_dict(torch.load(gan_ckpt, map_location=device, weights_only=True))
            print(f"[M2-2C] Loaded existing checkpoint {gan_ckpt}")
        elif args.only_stage in ("all", "2c"):
            disc = ArcFaceFeatureDiscriminator(evaluator.id_encoder, sample_res=img_size)
            gan_trainer = ArcFaceGANTrainer(
                bf_gan, disc, lr_g=cfg.stage2.gan_lr_g, lr_d=cfg.stage2.gan_lr_d,
                adv_weight=cfg.stage2.gan_adv_weight, r1_gamma=cfg.stage2.gan_r1_gamma, r2_gamma=cfg.stage2.gan_r2_gamma,
            )
            start_it = 0
            if gan_resume.exists() and not args.smoke:
                ck = torch.load(gan_resume, map_location=device, weights_only=False)
                bf_gan.load_state_dict(ck["model"])
                disc.heads.load_state_dict(ck["disc_heads"])
                gan_trainer.opt_g.load_state_dict(ck["opt_g"])
                gan_trainer.opt_d.load_state_dict(ck["opt_d"])
                gan_history = ck.get("history", [])
                start_it = int(ck["it"])
                print(f"[M2-2C-GAN] Resumed from {gan_resume} at it {start_it}/{gan_iters}")
            gan_loader_iter = None if args.smoke else iter(train_loader)
            for it in range(start_it, gan_iters):
                if args.smoke:
                    x0_full = train_imgs[:2].to(device)
                    m_full = generate_mask("half_face", image_size=img_size, seed=200 + it).unsqueeze(0).repeat(2, 1, 1, 1).to(device)
                    y_full = corrupt_observation(x0_full, m_full)
                    chunks = [(x0_full, m_full, y_full)]
                else:
                    try:
                        batch = next(gan_loader_iter)
                    except StopIteration:
                        gan_loader_iter = iter(train_loader)
                        batch = next(gan_loader_iter)
                    x0_full = batch["x_gt"][:4].to(device)
                    m_full = batch["mask"][:4].to(device)
                    y_full = batch["y"][:4].to(device)
                    chunks = [(x0_full[0:2], m_full[0:2], y_full[0:2]), (x0_full[2:4], m_full[2:4], y_full[2:4])]

                n_chunks = len(chunks)
                rec_acc: Dict[str, float] = {}
                for ci, (xb, mb, yb) in enumerate(chunks):
                    def fast_fake(xb=xb, mb=mb, yb=yb):
                        z = mb * yb + (1.0 - mb) * torch.randn_like(yb)
                        dt = 1.0 / fast_steps
                        for s in range(fast_steps):
                            t_val = 1.0 - s * dt
                            def euler_step(z_in, _t=t_val):
                                with bf16_ctx():
                                    t = torch.full((yb.shape[0],), _t, device=device, dtype=z_in.dtype)
                                    return mb * yb + (1.0 - mb) * (z_in - dt * bf_gan(z_in, yb, mb, t))
                            if torch.is_grad_enabled():
                                z = torch_ckpt(euler_step, z, use_reentrant=False)
                            else:
                                z = euler_step(z)
                        return z.float().clamp(-1.0, 1.0)

                    def base_cfm(xb=xb, mb=mb, yb=yb):
                        with bf16_ctx():
                            return compute_cfm_loss(bf_gan, xb, yb, mb)[0]

                    def aux_fake(xf, xb=xb, mb=mb):
                        miss = 1.0 - mb
                        n_miss = (miss.sum(dim=(1, 2, 3)) * xf.shape[1]).clamp(min=1.0)
                        l1_miss = ((xf - xb).abs() * miss).sum(dim=(1, 2, 3)) / n_miss
                        lp = evaluator.compute_lpips_diff(xf, xb)
                        sm = compute_seam_error(xf, mb)
                        return (1.0 * l1_miss + 1.0 * lp + 0.5 * sm).mean()

                    crec = gan_trainer.train_step(
                        x_real=xb,
                        x_fake_fn=fast_fake,
                        base_loss_fn=base_cfm,
                        zero_grad=(ci == 0),
                        step_opt=(ci == n_chunks - 1),
                        loss_scale=1.0 / n_chunks,
                        aux_fake_loss_fn=aux_fake,
                    )
                    for k, v in crec.items():
                        rec_acc[k] = rec_acc.get(k, 0.0) + v / n_chunks
                rec = rec_acc
                gan_history.append(rec)
                if (it + 1) % 50 == 0 or it == 0:
                    print(f"[M2-2C-GAN] it={it+1}/{gan_iters} d_loss={rec['d_loss']:.4f} g_loss={rec['g_loss']:.4f} aux={rec['aux_loss']:.4f} r1={rec['r1']:.4f} r2={rec['r2']:.4f} base={rec['base_loss']:.4f}", flush=True)
                if not args.smoke and (it + 1) % 100 == 0:
                    atomic_save({"it": it + 1, "model": bf_gan.state_dict(), "disc_heads": disc.heads.state_dict(), "opt_g": gan_trainer.opt_g.state_dict(), "opt_d": gan_trainer.opt_d.state_dict(), "history": gan_history[-20:]}, gan_resume)
            atomic_save(bf_gan.state_dict(), gan_ckpt)
            del disc, gan_trainer
        bf_gan.cpu()
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()

    if args.only_stage not in ("all", "eval"):
        print(f"[M2] Finished stage {args.only_stage}", flush=True)
        return

    # --- Unified Evaluation + 8-Seed Diversity Variance Heatmap ---
    bf_model.to(device).eval(); bf_grpo.to(device).eval(); bf_grpo_hack.to(device).eval(); bf_gan.to(device).eval()
    eval_n = 2 if args.smoke else 20
    metrics_acc: Dict[str, list] = {k: [] for k in ("BridgeFlow-ODE", "Flow+FK-SMC(K=4)", "Flow-GRPO", "Flow-GRPO(NoKL)", "Flow+ArcFace-GAN")}
    vis_rows = []
    for i in range(eval_n):
        if args.smoke:
            x0 = test_imgs[i : i + 1].to(device)
            m = generate_mask("half_face", image_size=img_size, seed=500 + i).unsqueeze(0).to(device)
            y = corrupt_observation(x0, m)
        else:
            item = test_ds[i]
            x0, m, y = item["x_gt"].unsqueeze(0).to(device), item["mask"].unsqueeze(0).to(device), item["y"].unsqueeze(0).to(device)

        steerer = FeynmanKacSteerer(
            reward_fn=lambda imgs: evaluator.composite_reward(imgs, m.repeat(imgs.shape[0], 1, 1, 1), x_ref=x0.repeat(imgs.shape[0], 1, 1, 1))
        )
        preds = {
            "BridgeFlow-ODE": sample_bridge_flow_ode(bf_model, y, m, num_steps=eval_steps)[0],
            "Flow+FK-SMC(K=4)": sample_flow_sde_fk_smc(bf_model, y, m, num_steps=eval_steps, steerer=steerer, num_particles=4, resample_every=2)[0],
            "Flow-GRPO": sample_bridge_flow_ode(bf_grpo, y, m, num_steps=eval_steps)[0],
            "Flow-GRPO(NoKL)": sample_bridge_flow_ode(bf_grpo_hack, y, m, num_steps=eval_steps)[0],
            "Flow+ArcFace-GAN": sample_bridge_flow_ode(bf_gan, y, m, num_steps=eval_steps)[0],
        }
        row = {"Input": y, "GT": x0, **preds}
        if i < 4:
            vis_rows.append(row)
        for name, p in preds.items():
            ev = evaluator.evaluate_batch(p, x0, m)
            metrics_acc[name].append({k: float(v.mean().item()) for k, v in ev.items()})

    # 8-seed diversity heatmap on first test image (GRPO vs ArcFace-GAN mode collapse test)
    x0_0, m_0, y_0 = vis_rows[0]["GT"], generate_mask("half_face", image_size=img_size, seed=500).unsqueeze(0).to(device), vis_rows[0]["Input"]
    n_seeds = 4 if args.smoke else 8
    std_maps = {}
    for label, mdl, stp in [("BridgeFlow-ODE", bf_model, eval_steps), ("Flow-GRPO", bf_grpo, eval_steps), ("Flow+ArcFace-GAN", bf_gan, eval_steps)]:
        samps = torch.cat([sample_bridge_flow_ode(mdl, y_0, m_0, num_steps=stp)[0] for _ in range(n_seeds)], dim=0)
        std_maps[label], _ = compute_seed_variance_map(samps)
    save_seed_variance_figure(std_maps, m_0, Path(cfg.figures_dir) / "m2_seed_variance_grpo_vs_gan.png")
    save_comparison_grid(vis_rows, ["Input", "GT", "BridgeFlow-ODE", "Flow+FK-SMC(K=4)", "Flow-GRPO", "Flow-GRPO(NoKL)", "Flow+ArcFace-GAN"], Path(cfg.figures_dir) / "m2_flow_3paradigms.png", title="Milestone 2: Flow Backbone — Zero-Shot FK-SMC vs GRPO vs ArcFace-GAN (Unified 20 NFE)")

    summary = {
        name: {k: float(sum(r[k] for r in recs) / len(recs)) for k in recs[0].keys()}
        for name, recs in metrics_acc.items()
    }
    Path(cfg.results_dir).mkdir(parents=True, exist_ok=True)
    with open(Path(cfg.results_dir) / "milestone2_flow_3paradigms.json", "w") as f:
        json.dump({"metrics": summary, "grpo_tail": grpo_history[-5:], "hack_tail": hack_history[-5:], "gan_tail": gan_history[-5:]}, f, indent=2)
    print("Milestone 2 complete! Saved results/milestone2_flow_3paradigms.json")


if __name__ == "__main__":
    main()
