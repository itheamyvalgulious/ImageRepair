"""Milestone 4 Runner: Aggregate 3x3 Orthogonal Results into Markdown Summary & Report Tables."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from configs.config import ProjectConfig


def load_json_if_exists(path: Path):
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return None


def format_table(rows_dict: dict, title: str) -> str:
    lines = [f"### {title}", "", "| Method | PSNR (↑) | SSIM (↑) | LPIPS (↓) | ArcFace (↑) | Seam (↓) |", "| :--- | :---: | :---: | :---: | :---: | :---: |"]
    for name, m in rows_dict.items():
        lines.append(
            f"| {name} | {m.get('psnr', 0):.2f} | {m.get('ssim', 0):.4f} | "
            f"{m.get('lpips', 0):.4f} | {m.get('arcface', 0):.4f} | {m.get('seam', 0):.4f} |"
        )
    return "\n".join(lines) + "\n"


def main():
    cfg = ProjectConfig()
    res_dir = Path(cfg.results_dir)
    m1 = load_json_if_exists(res_dir / "milestone1_zero_shot.json")
    m2 = load_json_if_exists(res_dir / "milestone2_flow_3paradigms.json")
    # DEPRECATED (2026-12-12): Milestone 3 (Mini-MAR route) is officially dropped.
    # milestone3_mar_3paradigms.json is intentionally NOT aggregated anymore.

    sections = [
        "# Milestone 4: Benchmark Summary — Stage 1 (Official DDPM) & Stage 2 (Flow Matching)\n",
        "> Note: Milestone 3 (Mini-MAR) has been officially deprecated and is excluded from this report.\n",
    ]
    if m1:
        for mask_type, methods in m1.items():
            sections.append(format_table(methods, f"Stage 1 Zero-Shot (Official DDPM) — {mask_type}"))
    if m2 and "metrics" in m2:
        sections.append(format_table(m2["metrics"], "Stage 2 Flow Matching Backbone (Bridge Flow / FK-SMC / GRPO / ArcFace-GAN, unified 20 NFE)"))

    out_md = res_dir / "REPORT_SUMMARY.md"
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(sections), encoding="utf-8")
    print(f"Milestone 4 summary written to {out_md}")


if __name__ == "__main__":
    main()
