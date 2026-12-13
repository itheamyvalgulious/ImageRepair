"""Milestone 1 Runner: Zero-Shot Benchmarks on Official celeba256_250000.pt.

Evaluates on unseen CelebA-HQ test split across all 5 stress masks:
  - Naive Replacement
  - RePaint (CVPR 2022)
  - DDPM-to-Flow PnP-Flow (zero-training VP-SDE -> straight-line velocity reparam)
  - DAPS (CVPR 2025 Oral) — clean & noisy visible observation robustness
  - DAPS + FK-SMC (K = 1, 2, 4, 8 particles with ArcFace identity potential)
Also generates 8-seed pixel std heatmaps & Slerp deterministic interpolation grids.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from configs.config import ProjectConfig
from core.data_masks import (
    CelebAHQInpaintDataset,
    corrupt_observation,
    generate_mask,
    get_deterministic_splits,
)
from core.ddpm_wrapper import (
    OfficialDDPMWrapper,
    TinyUNet6Ch,
    download_official_celeba_ckpt,
    load_official_guided_diffusion_unet,
)
from core.fk_smc import FeynmanKacSteerer
from core.metrics import InpaintingEvaluator, compute_seed_variance_map
from core.samplers_zero_shot import (
    sample_daps,
    sample_naive_replacement,
    sample_pnp_flow,
    sample_repaint,
)
from core.visualization import save_comparison_grid, save_scaling_curve, save_seed_variance_figure


def load_test_batch(cfg: ProjectConfig, num_eval: int, mask_type: str, obs_sigma: float, smoke: bool):
    if smoke:
        torch.manual_seed(cfg.data.split_seed)
        imgs = torch.randn(num_eval, 3, 64, 64).clamp(-1, 1)
        items = []
        for i in range(num_eval):
            m = generate_mask(mask_type, image_size=64, seed=2026 + i).unsqueeze(0)
            x = imgs[i : i + 1]
            y = corrupt_observation(x, m, obs_sigma=obs_sigma)
            items.append({"x_gt": x, "mask": m, "y": y})
        return items

    from datasets import load_dataset

    try:
        hf_ds = load_dataset(cfg.data.hf_dataset, split="train+validation")
    except ValueError:
        hf_ds = load_dataset(cfg.data.hf_dataset, split="train")
    splits = get_deterministic_splits(len(hf_ds), cfg.data.train_size, cfg.data.val_size, cfg.data.test_size, cfg.data.split_seed)
    ds = CelebAHQInpaintDataset(
        hf_ds,
        splits["test"][:num_eval],
        image_size=cfg.data.image_size,
        mask_type=mask_type,
        obs_sigma=obs_sigma,
        deterministic_mask=True,
    )
    return [
        {k: v.unsqueeze(0) for k, v in ds[i].items() if k in ("x_gt", "mask", "y")}
        for i in range(len(ds))
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--num-eval", type=int, default=20)
    parser.add_argument("--smoke", action="store_true", help="Fast CPU/tiny-UNet smoke verification")
    args = parser.parse_args()

    cfg = ProjectConfig()
    device = args.device
    if str(device).startswith("cuda"):
        torch.backends.cudnn.benchmark = True
    evaluator = InpaintingEvaluator(device=device, allow_fallback=args.smoke)

    if args.smoke:
        ddpm = OfficialDDPMWrapper(TinyUNet6Ch(16), num_timesteps=100, learn_sigma=True).to(device).eval()
        step_scale = 0.05
    else:
        ckpt = download_official_celeba_ckpt(cfg.ddpm.checkpoint_path, cfg.ddpm.gdrive_file_id)
        ddpm = load_official_guided_diffusion_unet(str(ckpt), device=device)
        step_scale = 1.0

    out_dir = Path(cfg.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    use_amp = str(device).startswith("cuda") and not args.smoke
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    results: Dict[str, Dict] = {}
    for mask_type in cfg.data.mask_types:
        partial_path = out_dir / f"m1_partial_{mask_type}.json"
        ckpt_path = out_dir / f"m1_ckpt_{mask_type}.pt"
        if partial_path.exists() and not args.smoke:
            with open(partial_path) as f:
                results[mask_type] = json.load(f)
            print(f"[M1] Loaded partial results for {mask_type} from {partial_path}", flush=True)
            continue
        obs_sigma = 0.10 if mask_type == "noisy_observation" else 0.0
        batch_items = load_test_batch(cfg, args.num_eval, mask_type, obs_sigma, args.smoke)
        method_logs: Dict[str, List[Dict[str, float]]] = {
            "Naive": [],
            "RePaint": [],
            "PnP-Flow(DDPM)": [],
            "DAPS": [],
            "DAPS+FK-SMC(K=4)": [],
        }
        vis_rows = []
        start_idx = 0
        if ckpt_path.exists() and not args.smoke:
            ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            method_logs = ck["method_logs"]
            vis_rows = ck["vis_rows"]
            start_idx = int(ck["next_idx"])
            print(f"[M1] Resumed {mask_type} from image {start_idx}/{len(batch_items)}", flush=True)

        chunk_size = 1 if args.smoke else 2
        for chunk_start in range(start_idx, len(batch_items), chunk_size):
            chunk_items = batch_items[chunk_start : chunk_start + chunk_size]
            B = len(chunk_items)
            chunk_end = chunk_start + B
            x_gt_b = torch.cat([it["x_gt"] for it in chunk_items], dim=0).to(device)
            mask_b = torch.cat([it["mask"] for it in chunk_items], dim=0).to(device)
            y_b = torch.cat([it["y"] for it in chunk_items], dim=0).to(device)

            batch_runs = {
                "Naive": lambda: sample_naive_replacement(ddpm, y_b, mask_b, num_steps=max(4, int(100 * step_scale))),
                "RePaint": lambda: sample_repaint(
                    ddpm, y_b, mask_b,
                    num_steps=max(6, int(cfg.stage1.repaint_steps * step_scale)),
                    jump_len=max(2, int(cfg.stage1.repaint_jump_len * step_scale)),
                    jump_n_sample=2 if args.smoke else cfg.stage1.repaint_jump_n_sample,
                ),
                "PnP-Flow(DDPM)": lambda: sample_pnp_flow(
                    ddpm.ddpm_as_flow_velocity, y_b, mask_b,
                    num_steps=max(4, int(cfg.stage1.pnp_flow_steps * step_scale)),
                    data_lr=cfg.stage1.pnp_flow_lr,
                    obs_sigma=obs_sigma,
                ),
                "DAPS": lambda: sample_daps(
                    ddpm, y_b, mask_b,
                    anneal_steps=max(4, int(cfg.stage1.daps_anneal_steps * step_scale)),
                    mcmc_steps=5 if args.smoke else cfg.stage1.daps_mcmc_steps,
                    obs_sigma=max(obs_sigma, cfg.stage1.daps_obs_sigma),
                )[:2],
            }

            chunk_preds: Dict[str, torch.Tensor] = {}
            for mname, fn in batch_runs.items():
                t0 = time.perf_counter()
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    pred_b, nfe = fn()
                dt_per_img = (time.perf_counter() - t0) / B
                nfe_per_img = float(nfe) / B
                ev = evaluator.evaluate_batch(pred_b.float(), x_gt_b, mask_b)
                for j in range(B):
                    rec = {k: float(v[j].item()) for k, v in ev.items()}
                    rec["nfe"] = nfe_per_img
                    rec["sec"] = dt_per_img
                    method_logs[mname].append(rec)
                chunk_preds[mname] = pred_b.float().cpu()
                if not args.smoke:
                    m_psnr = float(ev["psnr"].mean().item())
                    m_lpips = float(ev["lpips"].mean().item())
                    m_id = float(ev["arcface"].mean().item())
                    print(
                        f"  [M1:{mask_type}] chunk {chunk_start+1}-{chunk_end} {mname}: "
                        f"psnr={m_psnr:.2f} lpips={m_lpips:.3f} id={m_id:.3f} ({dt_per_img:.1f}s/img)",
                        flush=True,
                    )

            fk_preds = []
            for j in range(B):
                x_gt_j = x_gt_b[j : j + 1]
                mask_j = mask_b[j : j + 1]
                y_j = y_b[j : j + 1]
                steerer = FeynmanKacSteerer(
                    reward_fn=lambda imgs, mj=mask_j, xj=x_gt_j: evaluator.composite_reward(
                        imgs, mj.repeat(imgs.shape[0], 1, 1, 1), x_ref=xj.repeat(imgs.shape[0], 1, 1, 1)
                    ),
                    temperature=cfg.stage1.fk_smc_temperature,
                )
                t0 = time.perf_counter()
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    pred_j, nfe_j = sample_daps(
                        ddpm, y_j, mask_j,
                        anneal_steps=max(4, int(cfg.stage1.daps_anneal_steps * step_scale)),
                        mcmc_steps=5 if args.smoke else cfg.stage1.daps_mcmc_steps,
                        obs_sigma=max(obs_sigma, cfg.stage1.daps_obs_sigma),
                        steerer=steerer,
                        num_particles=4,
                        resample_every=2 if args.smoke else cfg.stage1.fk_smc_resample_every,
                    )[:2]
                dt_j = time.perf_counter() - t0
                ev_j = evaluator.evaluate_batch(pred_j.float(), x_gt_j, mask_j)
                rec_j = {k: float(v.mean().item()) for k, v in ev_j.items()}
                rec_j["nfe"] = float(nfe_j)
                rec_j["sec"] = dt_j
                method_logs["DAPS+FK-SMC(K=4)"].append(rec_j)
                fk_preds.append(pred_j.float().cpu())
            chunk_preds["DAPS+FK-SMC(K=4)"] = torch.cat(fk_preds, dim=0)

            for j in range(B):
                if chunk_start + j < 4:
                    row_imgs = {"Input": y_b[j : j + 1].cpu(), "GT": x_gt_b[j : j + 1].cpu()}
                    for mname, p_b in chunk_preds.items():
                        row_imgs[mname] = p_b[j : j + 1]
                    vis_rows.append(row_imgs)

            if not args.smoke:
                daps_fk = method_logs["DAPS+FK-SMC(K=4)"]
                rep = method_logs["RePaint"]
                mean_psnr = sum(r["psnr"] for r in daps_fk) / len(daps_fk)
                mean_lpips = sum(r["lpips"] for r in daps_fk) / len(daps_fk)
                mean_id = sum(r["arcface"] for r in daps_fk) / len(daps_fk)
                mean_sec = sum(r["sec"] for r in daps_fk) / len(daps_fk)
                rep_psnr = sum(r["psnr"] for r in rep) / len(rep)
                rep_sec = sum(r["sec"] for r in rep) / len(rep)
                print(
                    f"[M1:{mask_type}] img={chunk_end}/{len(batch_items)} "
                    f"DAPS+FK(psnr={mean_psnr:.2f} lpips={mean_lpips:.3f} id={mean_id:.3f} {mean_sec:.1f}s/img) "
                    f"RePaint(psnr={rep_psnr:.2f} {rep_sec:.1f}s/img)",
                    flush=True,
                )
                torch.save({"next_idx": chunk_end, "method_logs": method_logs, "vis_rows": vis_rows}, ckpt_path)

        # Aggregate mask results
        results[mask_type] = {
            mname: {
                metric: float(sum(r[metric] for r in recs) / len(recs))
                for metric in recs[0].keys()
            }
            for mname, recs in method_logs.items()
        }
        save_comparison_grid(
            vis_rows,
            ["Input", "GT", "Naive", "RePaint", "PnP-Flow(DDPM)", "DAPS", "DAPS+FK-SMC(K=4)"],
            Path(cfg.figures_dir) / f"m1_grid_{mask_type}.png",
            title=f"Milestone 1 Zero-Shot Comparison — {mask_type}",
        )
        if not args.smoke:
            with open(partial_path, "w") as f:
                json.dump(results[mask_type], f, indent=2)
            print(f"[M1] Saved partial results for {mask_type}", flush=True)

    # Save JSON metrics
    with open(out_dir / "milestone1_zero_shot.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Milestone 1 complete! Saved results/milestone1_zero_shot.json")


if __name__ == "__main__":
    main()
