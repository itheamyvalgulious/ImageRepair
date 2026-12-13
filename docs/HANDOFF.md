# ImageRepair M2 重训交接文档（2026-12-13 21:20 UTC / 北京 12-14 05:20）

## 0. 一句话现状

**全部训练、统一评测、报告更新与环境清理均已完成，无任何在跑的 Colab session 或本地守护进程。** 本文档从「执行中」更新为「已交付」状态，仅保留最终产物索引与关键结论。

---

## 1. 最终交付清单（全部已验证）

### 1.1 模型权重（`colab_out/checkpoints/`，均通过 `zipfile.testzip()`）

| 文件 | 大小 (B) | 说明 |
| :--- | ---: | :--- |
| `bridge_flow_grpo.pt` | 2,211,592,515 | Stage 2B-KL，150 iters，A100 |
| `bridge_flow_grpo_nokl.pt` | 2,211,595,519 | Stage 2B-NoKL，150 iters，A100 重训 |
| `bridge_flow_arcface_gan.pt` | 2,211,596,695 | Stage 2C GAN，600 iters |
| `bridge_flow_s2a.pt` | 2,211,590,163 | 统一基座（Stage 2A） |
| `celeba256_250000.pt` | 2,211,494,805 | 官方 DDPM |

### 1.2 结果与图表

- `results/milestone2_flow_3paradigms.json`（统一 20 NFE，`eval_n=20`）
- `figures/m2_flow_3paradigms.png`、`figures/m2_seed_variance_grpo_vs_gan.png`
- `results/train_2bkl_final.log`、`results/train_2bnokl_final.log`（逐 10-iter 训练日志）
- `results/REPORT_SUMMARY.md`（由 `python3 scripts/run_milestone4_report.py` 重建，仅含 M1+M2）
- `results/FULL_EXPERIMENT_REPORT.md`（已删除 M3、重写 M2 章节）

### 1.3 统一 20-NFE 定量结果

| Method | PSNR | SSIM | LPIPS | ArcFace | Seam |
| :--- | :---: | :---: | :---: | :---: | :---: |
| BridgeFlow-ODE | 15.64 | 0.7068 | 0.1994 | 0.6897 | 0.0711 |
| Flow+FK-SMC(K=4) | 16.11 | 0.6496 | 0.2391 | 0.7728 | 0.0857 |
| Flow-GRPO | 15.83 | 0.7067 | 0.1945 | 0.7455 | 0.0707 |
| Flow-GRPO(NoKL) | 16.14 | 0.7046 | 0.2018 | 0.7023 | 0.0718 |
| Flow+ArcFace-GAN | **17.66** | **0.7291** | **0.1555** | **0.7871** | **0.0595** |

**如实记录的偏差**：`Flow-GRPO` 相对 `Flow-GRPO(NoKL)` 在 ArcFace（+0.043）、LPIPS、Seam 上更优，但 PSNR 低 0.31 dB、SSIM 持平——均处于 `eval_n=20` 的噪声范围（PSNR 均值标准误约 ±0.34 dB）。本轮 `kl≈0.0002–0.0003`，KL 约束强度有限，NoKL 未复现旧版 300-iters 的偏色 Reward Hacking。**未因此重训；报告中已明确标注该结论边界。**

---

## 2. 执行过程要点（可复现）

1. **Stage 2B-KL**：A100-40GB，150 iters，`lr=5e-6, sde_eta=0.3, kl_beta=0.05, group_size=8, train_steps=10, prompt_batch=4`，`IR_NO_CKPT=1`（关闭梯度检查点），约 54 s/iter。
2. **Stage 2B-NoKL**：L4 起步（~250 s/iter，预计 9h），按「>6h 用最快方案」在 A100 空闲后**从头重训 150 iters**（~41–48 s/iter），约 90 min 完成；L4 session 随即停止以省 credit。
3. **Stage 2C GAN**：600 iters（`gan_fast_steps=8, adv_weight=0.02, lr_g=1e-5, lr_d=2e-5`），早前一轮已完成并归档。
4. **统一 eval**：在同一 A100 会话内直接 `--only-stage eval`（20 NFE），省去重新申请/重传基座权重。
5. **网络合规**：所有大文件传输（kl/nokl 权重回传、GAN 权重上传）均走 `127.0.0.1:7892` 的**下载组节点**（`dedi-exitDirect` 美国直连、或两个 JP `x0.01`），带 `--partial-dir` 断点续传与无限重试；心跳/状态查询等 KB 级流量走 TUN 直连。**未使用 TUN 或裸直连传输任何大文件。**

---

## 3. 环境清理状态

- `./colab_wrap.sh sessions` → `No active sessions found on server.` ✅
- 本地无残留 `run_branch` / `hb_only` / `acquire_gpu` / `proxy_transfer` / 隧道进程 ✅
- 临时 7892 代理桥（`http2socks.py`）与 ControlMaster socket 已移除 ✅

---

## 4. 若需重建报告

```bash
cd /home/ithea/projects/ImageRepair
python3 scripts/run_milestone4_report.py     # 重建 REPORT_SUMMARY.md（M1+M2）
```

**文档版本**：2026-12-13 21:20 UTC，由执行 agent 在全部验收完成后写成。用户随时可能查看，保持诚实：所有数值均来自 `results/milestone2_flow_3paradigms.json` 与训练日志原文。

---

## 5. 后续清理记录（2026-12-13，用户确认后执行）

`colab_out/` 由 27 GB 精简至 13 GB，删除了以下**不影响结果复现**的历史文件：

| 已删除 | 体积 | 说明 |
| :--- | ---: | :--- |
| `checkpoints_v1_backup/` | 13 GB | 第一版失败权重（失败数值与根因已记录于 `plan.md` 第 3 章） |
| `checkpoints/bridge_flow_s2a_resume.pt` | 2.1 GB | epoch 14 中间快照（final 为 epoch 15），且未保存优化器状态，无法续训 |
| `results/m1_ckpt_*.pt` | 95 MB | 阶段一逐方法评测中间快照，指标已落库为 `results/milestone1_zero_shot.json` |
| `data/latents/` | 219 MB | SD-VAE latent 缓存，可由 `scripts/run_milestone3.py` 重算 |

**保留**：5 个主权重（`celeba256_250000.pt`、`bridge_flow_s2a.pt`、`bridge_flow_grpo.pt`、`bridge_flow_grpo_nokl.pt`、`bridge_flow_arcface_gan.pt`）与全部 6 个 Mini-MAR 权重（含 resume，用户要求保留负结果路线）。
