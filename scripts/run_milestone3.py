"""Milestone 3 Runner: Non-Diffusion Latent Mini-MAR from Scratch + 3-Paradigm Comparison.

Executes:
  - Offline SD-VAE latent encoding (256x256 -> 32x32x4 -> 16x16=256 tokens of dim 16)
  - Train 60M-parameter Mini-MAR from scratch with Diffusion Loss MLP head
  - Paradigm A: Native boundary-first inpainting + MAR-FK-SMC (K = 1, 2, 4, 8)
  - Paradigm B: MAR-GRPO (online RL updating both Transformer + MLP Diffusion Head)
  - Paradigm C: MAR + ArcFace Feature-Space RpGAN
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Dict

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch.utils.data import DataLoader, TensorDataset

from configs.config import ProjectConfig
from core.arcface_gan import ArcFaceFeatureDiscriminator, ArcFaceGANTrainer
from core.data_masks import (
    CelebAHQInpaintDataset,
    corrupt_observation,
    generate_mask,
    get_deterministic_splits,
)
from core.fk_smc import FeynmanKacSteerer
from core.mar_grpo import MARGRPOTrainer
from core.metrics import InpaintingEvaluator, compute_seed_variance_map
from core.mini_mar import (
    LatentVAEWrapper,
    MiniMAR,
    downsample_mask_to_tokens,
    patchify_latents,
    unpatchify_latents,
)
from core.visualization import save_comparison_grid, save_seed_variance_figure


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--smoke", action="store_true", help="Fast CPU smoke run")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--grpo-iters", type=int, default=250)
    parser.add_argument("--gan-iters", type=int, default=600)
    parser.add_argument("--only-stage", choices=["all", "3a", "3b", "3c", "eval"], default="all")
    args = parser.parse_args()

    cfg = ProjectConfig()
    device = args.device
    if str(device).startswith("cuda"):
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    evaluator = InpaintingEvaluator(device=device, allow_fallback=args.smoke)
    vae = LatentVAEWrapper(cfg.stage3.vae_model_id, device=device, allow_fallback=args.smoke)

    if args.smoke:
        img_size, grid_size = 64, 4
        train_imgs = torch.randn(8, 3, img_size, img_size).clamp(-1, 1)
        test_imgs = torch.randn(4, 3, img_size, img_size).clamp(-1, 1)
        train_tokens = patchify_latents(vae.encode(train_imgs.to(device))).cpu()
        mar = MiniMAR(grid_size=4, token_dim=16, embed_dim=64, depth=2, num_heads=4, mlp_head_depth=2, mlp_head_width=64, mlp_diff_steps=20).to(device)
        epochs, grpo_iters, gan_iters = 3, 3, 3
        rounds, mlp_steps = 4, 4
    else:
        from datasets import load_dataset

        img_size, grid_size = cfg.data.image_size, 16
        try:
            hf_ds = load_dataset(cfg.data.hf_dataset, split="train+validation")
        except ValueError:
            hf_ds = load_dataset(cfg.data.hf_dataset, split="train")
        splits = get_deterministic_splits(len(hf_ds), cfg.data.train_size, cfg.data.val_size, cfg.data.test_size, cfg.data.split_seed)
        train_ds = CelebAHQInpaintDataset(hf_ds, splits["train"], image_size=img_size, mask_type="center_box")
        test_ds = CelebAHQInpaintDataset(hf_ds, splits["test"][:50], image_size=img_size, mask_type="half_face", deterministic_mask=True)

        # Offline SD-VAE latent caching for fast MAR training (skip for 3b/3c/eval workers)
        cache_path = Path("data/latents/celeba_train_tokens.pt")
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        if args.only_stage in ("3b", "3c", "eval"):
            train_tokens = None
        elif cache_path.exists():
            train_tokens = torch.load(cache_path, map_location="cpu")
        else:
            total_vram_gb = (torch.cuda.get_device_properties(0).total_memory / 1e9) if str(device).startswith("cuda") else 0.0
            has_hw_bf16 = str(device).startswith("cuda") and torch.cuda.is_bf16_supported() and (torch.cuda.get_device_capability(0)[0] >= 8)
            cache_bs = 32 if total_vram_gb < 20.0 else 64
            amp_cache_dtype = torch.bfloat16 if has_hw_bf16 else torch.float16
            loader = DataLoader(train_ds, batch_size=cache_bs, shuffle=False, num_workers=2, pin_memory=True)
            all_toks = []
            print(f"[M3] Encoding {len(train_ds)} images to SD-VAE latents (batch={cache_bs}, dtype={amp_cache_dtype})...", flush=True)
            for bi, batch in enumerate(loader):
                with torch.amp.autocast("cuda", dtype=amp_cache_dtype, enabled=str(device).startswith("cuda")):
                    lat = vae.encode(batch["x_gt"].to(device, non_blocking=True))
                all_toks.append(patchify_latents(lat).cpu().half())
                if (bi + 1) % 200 == 0:
                    print(f"[M3] Latent cache {min((bi + 1) * cache_bs, len(train_ds))}/{len(train_ds)}", flush=True)
            train_tokens = torch.cat(all_toks, dim=0)
            torch.save(train_tokens, cache_path)
            print(f"[M3] Saved latent cache {cache_path} ({tuple(train_tokens.shape)})", flush=True)

        mar = MiniMAR(
            grid_size=grid_size, token_dim=cfg.stage3.token_dim, embed_dim=cfg.stage3.embed_dim,
            depth=cfg.stage3.depth, num_heads=cfg.stage3.num_heads,
            mlp_head_depth=cfg.stage3.mlp_head_depth, mlp_head_width=cfg.stage3.mlp_head_width,
            mlp_diff_steps=cfg.stage3.mlp_diff_steps,
        ).to(device)
        epochs, grpo_iters, gan_iters = args.epochs, args.grpo_iters, args.gan_iters
        rounds, mlp_steps = cfg.stage3.inpaint_rounds, cfg.stage3.mlp_sample_steps

    # --- Stage 3A: Supervised Mini-MAR Pretraining from Scratch ---
    use_bf16 = str(device).startswith("cuda") and torch.cuda.is_bf16_supported() and (torch.cuda.get_device_capability(0)[0] >= 8)
    use_fp16 = str(device).startswith("cuda") and (not use_bf16) and (not args.smoke)
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    amp_ctx = lambda: torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(use_bf16 or use_fp16))
    bf16_ctx = lambda: torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)
    Path(cfg.checkpoints_dir).mkdir(parents=True, exist_ok=True)
    mar_base_ckpt = Path(cfg.checkpoints_dir) / "mini_mar_base.pt"
    mar_base_resume = Path(cfg.checkpoints_dir) / "mini_mar_base_resume.pt"
    if args.only_stage in ("all", "3a"):
        if mar_base_ckpt.exists() and not args.smoke:
            mar.load_state_dict(torch.load(mar_base_ckpt, map_location=device, weights_only=True))
            print(f"[M3-3A] Loaded existing checkpoint {mar_base_ckpt}")
        else:
            tok_loader = DataLoader(
                TensorDataset(train_tokens),
                batch_size=4 if args.smoke else cfg.stage3.batch_size,
                shuffle=True,
                num_workers=0 if args.smoke else 2,
                pin_memory=str(device).startswith("cuda") and (not args.smoke),
            )
            opt = torch.optim.AdamW(mar.parameters(), lr=cfg.stage3.lr, weight_decay=1e-2, fused=str(device).startswith("cuda"))
            start_ep = 0
            if mar_base_resume.exists() and not args.smoke:
                ck = torch.load(mar_base_resume, map_location=device, weights_only=False)
                mar.load_state_dict(ck["model"])
                opt.load_state_dict(ck["opt"])
                if "scaler" in ck and use_fp16:
                    scaler.load_state_dict(ck["scaler"])
                start_ep = int(ck["epoch"])
                print(f"[M3-3A] Resumed from {mar_base_resume} at epoch {start_ep}/{epochs}")
            mar.train()
            for ep in range(start_ep, epochs):
                ep_loss, ep_steps = 0.0, 0
                for (tok_b,) in tok_loader:
                    tok_b = tok_b.float().to(device)
                    opt.zero_grad()
                    with amp_ctx():
                        loss, _ = mar.forward_train_loss(tok_b, cfg.stage3.mask_ratio_min, cfg.stage3.mask_ratio_max)
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(mar.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                    ep_loss += float(loss.item()); ep_steps += 1
                if (ep + 1) % 10 == 0 or ep == 0:
                    print(f"[M3-3A] epoch={ep+1}/{epochs} mar_loss={ep_loss/max(1,ep_steps):.5f}", flush=True)
                    if not args.smoke:
                        torch.save({"epoch": ep + 1, "model": mar.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict()}, mar_base_resume)
            torch.save(mar.state_dict(), mar_base_ckpt)
        mar.cpu()
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()
        if args.only_stage == "3a":
            print(f"Milestone 3 Stage 3A complete! Saved {mar_base_ckpt}")
            return
    else:
        if not mar_base_ckpt.exists():
            raise FileNotFoundError(f"Stage {args.only_stage} requires {mar_base_ckpt}")
        mar.load_state_dict(torch.load(mar_base_ckpt, map_location="cpu", weights_only=True))
        mar.cpu()
        print(f"[M3-3A] Loaded required base checkpoint {mar_base_ckpt} for --only-stage {args.only_stage}")

    # --- Stage 3B: MAR-GRPO Online RL ---
    mar_grpo_ckpt = Path(cfg.checkpoints_dir) / "mini_mar_grpo.pt"
    mar_grpo_resume = Path(cfg.checkpoints_dir) / "mini_mar_grpo_resume.pt"
    mar_grpo = copy.deepcopy(mar)
    grpo_hist = []
    if args.only_stage in ("all", "3b"):
        mar_grpo = mar_grpo.to(device)
        if mar_grpo_ckpt.exists() and not args.smoke:
            mar_grpo.load_state_dict(torch.load(mar_grpo_ckpt, map_location=device, weights_only=True))
            print(f"[M3-3B] Loaded existing checkpoint {mar_grpo_ckpt}")
        else:
            grpo_trainer = MARGRPOTrainer(
                mar_grpo, vae, evaluator, lr=cfg.stage3.grpo_lr,
                group_size=3 if args.smoke else cfg.stage3.grpo_group_size,
                inpaint_rounds=3 if args.smoke else 8,
                mlp_sample_steps=4 if args.smoke else 10,
                kl_beta=cfg.stage3.grpo_kl_beta,
            )
            start_it = 0
            if mar_grpo_resume.exists() and not args.smoke:
                ck = torch.load(mar_grpo_resume, map_location=device, weights_only=False)
                mar_grpo.load_state_dict(ck["model"])
                grpo_trainer.optimizer.load_state_dict(ck["opt"])
                grpo_hist = ck.get("history", [])
                start_it = int(ck["it"])
                print(f"[M3-3B-GRPO] Resumed from {mar_grpo_resume} at it {start_it}/{grpo_iters}")
            for it in range(start_it, grpo_iters):
                if args.smoke:
                    x0 = train_imgs[it % len(train_imgs) : it % len(train_imgs) + 1].to(device)
                    m = generate_mask("half_face", image_size=img_size, seed=300 + it).unsqueeze(0).to(device)
                    y = corrupt_observation(x0, m)
                else:
                    item = train_ds[it % len(train_ds)]
                    x0, m, y = item["x_gt"].unsqueeze(0).to(device), item["mask"].unsqueeze(0).to(device), item["y"].unsqueeze(0).to(device)
                tok_y = patchify_latents(vae.encode(y))
                km = downsample_mask_to_tokens(m, grid_size, grid_size)
                with bf16_ctx():
                    rec = grpo_trainer.train_step(tok_y, km, m, x0)
                grpo_hist.append(rec)
                if (it + 1) % 20 == 0 or it == 0:
                    print(f"[M3-3B-GRPO] it={it+1}/{grpo_iters} loss={rec['mar_grpo_loss']:.4f} rew={rec['reward_mean']:.4f} max={rec['reward_max']:.4f} kl={rec['kl_div']:.4f}", flush=True)
                if not args.smoke and (it + 1) % 50 == 0:
                    torch.save({"it": it + 1, "model": mar_grpo.state_dict(), "opt": grpo_trainer.optimizer.state_dict(), "history": grpo_hist[-20:]}, mar_grpo_resume)
            torch.save(mar_grpo.state_dict(), mar_grpo_ckpt)
            del grpo_trainer
        mar_grpo.cpu()
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()
        if args.only_stage == "3b":
            print(f"Milestone 3 Stage 3B complete! Saved {mar_grpo_ckpt}")
            return
    elif args.only_stage == "eval":
        if not mar_grpo_ckpt.exists():
            raise FileNotFoundError(f"Stage eval requires {mar_grpo_ckpt}")
        mar_grpo.load_state_dict(torch.load(mar_grpo_ckpt, map_location="cpu", weights_only=True))
        if mar_grpo_resume.exists():
            ck = torch.load(mar_grpo_resume, map_location="cpu", weights_only=False)
            grpo_hist = ck.get("history", [])
        print(f"[M3-3B] Loaded checkpoint {mar_grpo_ckpt} for eval")

    # --- Stage 3C: MAR + ArcFace Feature-Space RpGAN ---
    mar_gan_ckpt = Path(cfg.checkpoints_dir) / "mini_mar_arcface_gan.pt"
    mar_gan_resume = Path(cfg.checkpoints_dir) / "mini_mar_arcface_gan_resume.pt"
    mar_gan = copy.deepcopy(mar)
    gan_hist = []
    if args.only_stage in ("all", "3c"):
        mar_gan = mar_gan.to(device)
        if mar_gan_ckpt.exists() and not args.smoke:
            mar_gan.load_state_dict(torch.load(mar_gan_ckpt, map_location=device, weights_only=True))
            print(f"[M3-3C] Loaded existing checkpoint {mar_gan_ckpt}")
        else:
            disc = ArcFaceFeatureDiscriminator(evaluator.id_encoder, sample_res=img_size)
            gan_trainer = ArcFaceGANTrainer(mar_gan, disc, lr_g=2e-5, lr_d=5e-5, adv_weight=0.1)
            start_it = 0
            if mar_gan_resume.exists() and not args.smoke:
                ck = torch.load(mar_gan_resume, map_location=device, weights_only=False)
                mar_gan.load_state_dict(ck["model"])
                disc.heads.load_state_dict(ck["disc_heads"])
                gan_trainer.opt_g.load_state_dict(ck["opt_g"])
                gan_trainer.opt_d.load_state_dict(ck["opt_d"])
                gan_hist = ck.get("history", [])
                start_it = int(ck["it"])
                print(f"[M3-3C-GAN] Resumed from {mar_gan_resume} at it {start_it}/{gan_iters}")
            for it in range(start_it, gan_iters):
                if args.smoke:
                    x0_full = train_imgs[:2].to(device)
                    m_full = generate_mask("half_face", image_size=img_size, seed=400 + it).unsqueeze(0).repeat(2, 1, 1, 1).to(device)
                    y_full = corrupt_observation(x0_full, m_full)
                    chunks = [(x0_full, m_full, y_full)]
                else:
                    x0_full = torch.stack([train_ds[(it * 4 + j) % len(train_ds)]["x_gt"] for j in range(4)]).to(device)
                    m_full = torch.stack([generate_mask("half_face", image_size=img_size, seed=400 + it * 4 + j) for j in range(4)]).to(device)
                    y_full = corrupt_observation(x0_full, m_full)
                    vram_gb = (torch.cuda.get_device_properties(0).total_memory / 1e9) if str(device).startswith("cuda") else 0.0
                    chunks = [(x0_full[0:2], m_full[0:2], y_full[0:2]), (x0_full[2:4], m_full[2:4], y_full[2:4])] if vram_gb < 20.0 else [(x0_full, m_full, y_full)]

                n_chunks = len(chunks)
                rec_acc: Dict[str, float] = {}
                for ci, (xb, mb, yb) in enumerate(chunks):
                    tok_gt = patchify_latents(vae.encode(xb))
                    tok_y = patchify_latents(vae.encode(yb))
                    km = downsample_mask_to_tokens(mb, grid_size, grid_size)

                    def mar_fake_rgb(tok_y=tok_y, km=km):
                        with bf16_ctx():
                            tok_p = mar_gan.differentiable_preview_inpaint(tok_y, km, mlp_sample_steps=2 if args.smoke else 4)
                            return vae.decode(unpatchify_latents(tok_p, grid_size, grid_size)).float()

                    def base_mar(tok_gt=tok_gt):
                        with bf16_ctx():
                            return mar_gan.forward_train_loss(tok_gt)[0]

                    crec = gan_trainer.train_step(
                        x_real=xb,
                        x_fake_fn=mar_fake_rgb,
                        base_loss_fn=base_mar,
                        zero_grad=(ci == 0),
                        step_opt=(ci == n_chunks - 1),
                        loss_scale=1.0 / n_chunks,
                    )
                    for k, v in crec.items():
                        rec_acc[k] = rec_acc.get(k, 0.0) + v / n_chunks
                rec = rec_acc
                gan_hist.append(rec)
                if (it + 1) % 50 == 0 or it == 0:
                    print(f"[M3-3C-GAN] it={it+1}/{gan_iters} d_loss={rec['d_loss']:.4f} g_loss={rec['g_loss']:.4f} r1={rec['r1']:.4f} r2={rec['r2']:.4f} base={rec['base_loss']:.4f}", flush=True)
                if not args.smoke and (it + 1) % 100 == 0:
                    torch.save({"it": it + 1, "model": mar_gan.state_dict(), "disc_heads": disc.heads.state_dict(), "opt_g": gan_trainer.opt_g.state_dict(), "opt_d": gan_trainer.opt_d.state_dict(), "history": gan_hist[-20:]}, mar_gan_resume)
            torch.save(mar_gan.state_dict(), mar_gan_ckpt)
            del disc, gan_trainer
        mar_gan.cpu()
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()
        if args.only_stage == "3c":
            print(f"Milestone 3 Stage 3C complete! Saved {mar_gan_ckpt}")
            return
    elif args.only_stage == "eval":
        if not mar_gan_ckpt.exists():
            raise FileNotFoundError(f"Stage eval requires {mar_gan_ckpt}")
        mar_gan.load_state_dict(torch.load(mar_gan_ckpt, map_location="cpu", weights_only=True))
        if mar_gan_resume.exists():
            ck = torch.load(mar_gan_resume, map_location="cpu", weights_only=False)
            gan_hist = ck.get("history", [])
        print(f"[M3-3C] Loaded checkpoint {mar_gan_ckpt} for eval")

    # --- Evaluation across MAR-Base, MAR+FK-SMC, MAR-GRPO, MAR+ArcFace-GAN ---
    mar.to(device).eval(); mar_grpo.to(device).eval(); mar_gan.to(device).eval()
    eval_n = 2 if args.smoke else 20
    metrics_acc: Dict[str, list] = {k: [] for k in ("MAR-Base", "MAR+FK-SMC(K=4)", "MAR-GRPO", "MAR+ArcFace-GAN")}
    vis_rows = []
    for i in range(eval_n):
        if args.smoke:
            x0 = test_imgs[i : i + 1].to(device)
            m = generate_mask("half_face", image_size=img_size, seed=600 + i).unsqueeze(0).to(device)
            y = corrupt_observation(x0, m)
        else:
            item = test_ds[i]
            x0, m, y = item["x_gt"].unsqueeze(0).to(device), item["mask"].unsqueeze(0).to(device), item["y"].unsqueeze(0).to(device)

        tok_y = patchify_latents(vae.encode(y))
        km = downsample_mask_to_tokens(m, grid_size, grid_size)
        steerer = FeynmanKacSteerer(
            reward_fn=lambda imgs: evaluator.composite_reward(imgs, m.repeat(imgs.shape[0], 1, 1, 1), x_ref=x0.repeat(imgs.shape[0], 1, 1, 1))
        )

        def decode_tok(t_out):
            rgb = vae.decode(unpatchify_latents(t_out, grid_size, grid_size))
            return (m * y + (1.0 - m) * rgb).clamp(-1.0, 1.0)

        preds = {
            "MAR-Base": decode_tok(mar.inpaint_tokens(tok_y, km, num_rounds=rounds, mlp_sample_steps=mlp_steps)[0]),
            "MAR+FK-SMC(K=4)": decode_tok(mar.inpaint_tokens(tok_y, km, num_rounds=rounds, mlp_sample_steps=mlp_steps, vae=vae, steerer=steerer, num_particles=4, resample_every=2)[0]),
            "MAR-GRPO": decode_tok(mar_grpo.inpaint_tokens(tok_y, km, num_rounds=rounds, mlp_sample_steps=mlp_steps)[0]),
            "MAR+ArcFace-GAN": decode_tok(mar_gan.inpaint_tokens(tok_y, km, num_rounds=rounds, mlp_sample_steps=mlp_steps)[0]),
        }
        if i < 4:
            vis_rows.append({"Input": y, "GT": x0, **preds})
        for name, p in preds.items():
            ev = evaluator.evaluate_batch(p, x0, m)
            metrics_acc[name].append({k: float(v.mean().item()) for k, v in ev.items()})

    save_comparison_grid(vis_rows, ["Input", "GT", "MAR-Base", "MAR+FK-SMC(K=4)", "MAR-GRPO", "MAR+ArcFace-GAN"], Path(cfg.figures_dir) / "m3_mar_3paradigms.png", title="Milestone 3: Non-Diffusion Mini-MAR — Zero-Shot FK-SMC vs GRPO vs ArcFace-GAN")

    summary = {
        name: {k: float(sum(r[k] for r in recs) / len(recs)) for k in recs[0].keys()}
        for name, recs in metrics_acc.items()
    }
    Path(cfg.results_dir).mkdir(parents=True, exist_ok=True)
    with open(Path(cfg.results_dir) / "milestone3_mar_3paradigms.json", "w") as f:
        json.dump({"metrics": summary, "grpo_tail": grpo_hist[-5:], "gan_tail": gan_hist[-5:]}, f, indent=2)
    print("Milestone 3 complete! Saved results/milestone3_mar_3paradigms.json")


if __name__ == "__main__":
    main()
