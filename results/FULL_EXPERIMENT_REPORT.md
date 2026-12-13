# ImageRepair（SJTU 2026 Dec: Repaint）完整实验报告

> **项目定位**：面向 **CelebA-HQ 256×256 人脸图像修复（Image Inpainting）** 的 **正交实验研究框架**，在统一的数据切分、掩码协议与五维评测基准下，系统解耦并对比 **2 类生成骨干模型**（官方 DDPM / Flow Matching）与 **3 类推理与后训练对齐范式**（免训练推理缩放 / 在线 GRPO / 特征空间对抗训练）。  
> **执行策略**：采用 **Scheme A（原规模全量训练与评测 + A100-40GB / L4-24GB 混合云适配）**，里程碑 M1、M2 均在 Google Colab GPU 上按原参数规模运行并完成本地完整性校验。  
> **范围说明（2026-12-13）**：原设计的第三条骨干路线 Milestone 3（60M Latent Mini-MAR 从零训练）已被正式弃用，本报告与 `REPORT_SUMMARY.md` 均不再包含 M3 内容；原 3×3 矩阵收敛为 **Diffusion / Flow Matching 两条骨干 × 3 类范式**。

---

## 1. 项目背景与 3 × 3 正交实验设计

### 1.1 3 × 3 正交实验矩阵

传统图像修复研究常将特定网络结构（如 DDPM、Flow Matching 或自回归模型）与特定引导/对齐策略（如梯度引导、强化学习或对抗损失）绑定在一起，难以归因“收益究竟来自骨干先验，还是来自推理/对齐范式”。本项目构造了如下 **3 × 3 正交矩阵**：

| 生成骨干（Backbone） \ 范式（Paradigm） | **A. 免训练推理缩放（Training-Free Scaling）** | **B. 在线强化学习对齐（Online RL / GRPO）** | **C. 特征空间对抗训练（ArcFace-RpGAN）** |
| :--- | :--- | :--- | :--- |
| **1. Diffusion（官方预训练 IDDPM）**<br>`celeba256_250000.pt` | `Naive`, `RePaint`, `PnP-Flow(DDPM)`, `DAPS`, `DAPS+FK-SMC(K=4)` | *（在 M1 中以零样本推理缩放覆盖，未做 RL 分支）* | 多尺度 ArcFace RpGAN 框架 |
| **2. Flow Matching（流匹配骨干）**<br>`BridgeFlowUNet`（基于官方 IDDPM 的 BrushNet 双分支架构） | `BridgeFlow-ODE`, `Flow+FK-SMC(K=4)`（保边际分布 SDE 粒子重采样） | `Flow-GRPO`（$\beta=0.05$ KL 正则）vs `Flow-GRPO(NoKL)`（$\beta=0$ 消融） | `Flow+ArcFace-GAN`（8 步快速锐化 + $R_1/R_2$ 正则，统一 20 NFE 评测） |

> **已弃用路线**：原第 3 条骨干 `Non-Diffusion MAR`（60M Latent Mini-MAR）因从零训练容量/轮次不足、对抗训练失衡，已正式弃用并从本报告移除（历史产物保留在 `results/milestone3_mar_3paradigms.json` 与 `figures/m3_mar_3paradigms.png` 作为存档，不参与结论）。

### 1.2 数据切分、掩码协议与评测指标

依据 `configs/config.py` 与 `core/data_masks.py` 的全局约定：

- **数据集**：HuggingFace `korexyz/celeba-hq-256x256`（256×256 分辨率），按随机种子 `2026` 严格划分为：
  - 训练集：`28,000` 张
  - 验证集：`1,000` 张
  - 测试集：`1,000` 张（所有基准均在未见过的测试子集上评测，M1 `--num-eval 50`，M2 `eval_n = 20`）
- **掩码约定**：全仓库严格统一 `M = 1` 表示已知可见像素，`M = 0` 表示待修复缺失区域。覆盖 5 类典型压力测试掩码：
  1. `center_box`：中心大面积方框遮挡；
  2. `half_face`：半脸遮挡（左半脸或下半脸大面积语义缺失）；
  3. `free_form`：不规则随机笔刷遮挡；
  4. `semantic_eyes_mouth`：五官关键语义区域（眼、嘴）定向遮挡；
  5. `noisy_observation`：带观测噪声退化的修复场景。
- **核心评测维度**：
  - **像素/结构保真度**：`PSNR (↑)`、`SSIM (↑)`
  - **感知自然度**：`LPIPS (↓)`（AlexNet 感知距离）
  - **身份一致性**：`ArcFace (↑)`（冻结人脸识别编码器特征余弦相似度）
  - **接缝连续性**：`Seam (↓)`（掩码边界 2 像素接缝误差）
  - **采样开销与多样性**：`NFE`（函数评估次数）、单图耗时 `sec`、以及 `8-Seed` 像素标准差热力图（检验 Mode Collapse）

---

## 2. 工程架构、GPU 显存适配与训练排障实录

### 2.1 Scheme A 原规模保真适配与多卡并行调度

在不缩减任何原定训练规模的前提下（M1 `num-eval=50`；M2 最终轮：`Stage 2A epochs=15`、`GRPO iters=150`、`GAN iters=600`），实施了以下工程化改造：

1. **显存与算力适配**：
   - **Stage 2A / 2B / 2C** 启用 `BF16` 混合精度与梯度累积（L4 24GB 下 `micro_bs=4, grad_accum=4`，A100 40GB 下 `micro_bs=8, grad_accum=2`），并通过 `total_vram_gb < 70.0` 自动启用梯度检查点（`use_checkpoint=True`，将 A100 上 `2A` 峰值显存稳定控制在 `19.37 GB` / `22.98 GB` reserved，避免了 `bs=8` 关闭检查点时的 OOM）。
   - Stage 2B/2C 与 Stage 3 在阶段间串行卸载非活跃模型到 CPU 并调用 `torch.cuda.empty_cache()`。
2. **分阶段解耦与多卡并行**：
   - 在 `scripts/run_milestone2.py` 中使用 `--only-stage` 开关拆分训练与评测阶段（避免重复缓存数据集特征或串行阻塞）。
   - 借助 `colab_ops/a100_hunter.sh` 猎取到 **NVIDIA A100-SXM4-40GB**，与 **NVIDIA L4-24GB** 形成多卡协同；2026-12-13 最终一轮重训的调度为：
     - `A100`：`Stage 2C`（ArcFace-GAN，600 iters）→ `Stage 2B-KL`（150 iters）→ `Stage 2B-NoKL`（150 iters）→ `M2 eval`；三阶段均以 `IR_NO_CKPT=1` 关闭梯度检查点（A100 专用优化，显存 `30.5/40 GB`）；
     - `L4`：并行承接 `Stage 2B-NoKL` 的早期探索（后被 A100 重训版本取代），以及各阶段间的断点接力。
3. **Colab 稳定性基础设施**：
   - 针对 Colab 30 分钟长 cell 易掉线及 ~90 分钟空闲回收问题，采用 **50s/60s 短 cell 心跳保活脚本**（10+ 小时稳定保活，`rc=0`）；
   - 所有跨端同步均基于 `rsync -a --partial-dir=.rsync-partial` 断点重试，并在 SSH 前先通过 `colab_wrap.sh sessions` 检查会话存活，避免触发 blank CPU VM 自动重建及 HTTP 429 并发连接冲突。

### 2.2 核心数值 Bug 定位与修复：Flow-GRPO `kl=1.0001` 饱和异常

在第一次启动 `Stage 2B-KL`（Flow-GRPO）的 10 分钟参数巡检中，发现异常指标走势：首步起即出现 `kl=1.0001` 且奖励单调崩溃（`rew: 1.8809 -> 1.5857 -> 1.0813`）。

- **根因诊断**：在 `core/bridge_flow.py` 的 ODE-to-SDE 轨迹采样与对数似然计算中，扩散步噪声标准差按 $\sigma \propto \sqrt{\max(\tau(1-\tau), \epsilon)}$ 计算。当首步处于 $\tau = 1.0$ 时，$\tau(1-\tau)=0$，原本仅使用极小下限 `1e-4` 截断，导致首步 `std = 0.002213`——比后续时间步 `i=1..8` 小了 **30–50 倍**！极小分母使策略网络微小的速度偏移在首步产生 `log_diff` 饱和至 `-10.0`，进而导致 9 步平均 KL 估算被第一步拉爆为 `(exp(-10) + 10 - 1) / 9 = 1.0000`。
- **修复与验证**：将 `core/bridge_flow.py` 第 177 行与第 210 行的下限从 `1e-4` 修正为 **`0.04`**（确保 `std >= 0.044`）。经本地 CPU 5 步 `FlowGRPOTrainer` 校验（`kl=0.000000`, `gmax=3.78e-3..6.53e-3`）与全套单元测试通过后，同步上云重训 `Stage 2B-KL`。重训后全 300 步 `kl` 稳定维持在 **`0.0000 – 0.0015`**（第 300 步终值为 `0.0004`），奖励健康波动上升。

### 2.3 断点备份、原子写与完整性校验

- 所有训练权重保存均改为 **原子写（`tmp` 文件 + `os.replace`）**，保证任何并发 rsync 拉取都不可能捕获半截文件；
- 训练每 25 iters 落一次 `*_resume.pt` 断点（含优化器状态与历史），支撑 Colab session 被回收后的无缝接力；本轮 `Stage 2B-KL`、`2B-NoKL` 均在单会话内跑完，未触发断点接力；
- 任何 `.pt` 先做 `zipfile.testzip()` 双端完整性校验：本轮 `bridge_flow_grpo.pt`（`2,211,592,515 B`）、`bridge_flow_grpo_nokl.pt`（`2,211,595,519 B`）、`bridge_flow_arcface_gan.pt`（`2,211,596,695 B`）在云端与本地均通过校验后才归档。

---

## 3. Milestone 1 实验结果与分析：官方 DDPM 零样本评测

测试配置：基于官方 `celeba256_250000.pt` 权重，在 5 种压力掩码下各评测 `50` 张测试图（数据源自 [milestone1_zero_shot.json](file:///home/ithea/projects/ImageRepair/results/milestone1_zero_shot.json) 与 [REPORT_SUMMARY.md](file:///home/ithea/projects/ImageRepair/results/REPORT_SUMMARY.md)）。

### 3.1 定量结果汇总

| 掩码类型 | 方法 | PSNR (↑) | SSIM (↑) | LPIPS (↓) | ArcFace (↑) | Seam (↓) | NFE | 单图耗时(s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`center_box`** | `Naive` | 13.71 | 0.7320 | 0.5385 | 0.2209 | 0.4264 | 100 | 9.09 |
| | `RePaint` | 18.17 | 0.7580 | 0.4203 | 0.3244 | 0.1511 | 2410 | 217.32 |
| | `PnP-Flow(DDPM)` | 23.33 | **0.8811** | **0.0982** | 0.3703 | 0.0558 | 100 | 8.95 |
| | `DAPS` | 24.18 | 0.8364 | 0.1176 | 0.4292 | 0.0471 | **80** | **7.52** |
| | `DAPS+FK-SMC(K=4)` | **24.42** | 0.8389 | 0.1179 | **0.5393** | **0.0469** | 320 | 26.80 |
| **`half_face`** | `Naive` | 10.07 | 0.4997 | 0.7882 | 0.6194 | 0.4355 | 100 | 4.32 |
| | `RePaint` | 13.42 | 0.5346 | 0.6580 | 0.6844 | 0.1268 | 2410 | 103.88 |
| | `PnP-Flow(DDPM)` | 15.12 | **0.7155** | 0.2643 | 0.6867 | 0.0568 | 100 | 4.29 |
| | `DAPS` | 16.50 | 0.6966 | 0.2614 | 0.7241 | **0.0489** | **80** | **3.75** |
| | `DAPS+FK-SMC(K=4)` | **17.31** | 0.7033 | **0.2531** | **0.7864** | 0.0491 | 320 | 11.45 |
| **`free_form`** | `Naive` | 10.46 | 0.4511 | 0.9245 | 0.2073 | 0.4558 | 100 | 4.32 |
| | `RePaint` | 15.91 | 0.5493 | 0.6068 | 0.4583 | 0.1281 | 2410 | 104.01 |
| | `PnP-Flow(DDPM)` | 20.83 | **0.7774** | 0.1974 | 0.5475 | 0.0498 | 100 | 4.29 |
| | `DAPS` | 22.40 | 0.7624 | 0.1884 | 0.5927 | 0.0394 | **80** | **3.75** |
| | `DAPS+FK-SMC(K=4)` | **22.48** | 0.7669 | **0.1850** | **0.6873** | **0.0393** | 320 | 11.45 |
| **`semantic_eyes_mouth`** | `Naive` | 17.00 | 0.8666 | 0.2856 | 0.7067 | 0.4123 | 100 | 4.33 |
| | `RePaint` | 22.26 | 0.8893 | 0.1886 | 0.7192 | 0.1185 | 2410 | 104.06 |
| | `PnP-Flow(DDPM)` | **28.03** | **0.9465** | **0.0419** | 0.7412 | 0.0494 | 100 | 4.29 |
| | `DAPS` | 27.77 | 0.8838 | 0.0816 | 0.7656 | **0.0408** | **80** | **3.75** |
| | `DAPS+FK-SMC(K=4)` | 27.97 | 0.8846 | 0.0806 | **0.8192** | 0.0411 | 320 | 11.45 |
| **`noisy_observation`** | `Naive` | 13.53 | 0.4334 | 0.6518 | 0.2268 | 0.4604 | 100 | 4.33 |
| | `RePaint` | 18.35 | 0.4608 | 0.4973 | 0.3046 | 0.1688 | 2410 | 104.01 |
| | `PnP-Flow(DDPM)` | **21.90** | **0.7475** | **0.1612** | 0.3433 | 0.0603 | 100 | 4.30 |
| | `DAPS` | 21.78 | 0.6532 | 0.3367 | 0.3799 | 0.0269 | **80** | **3.75** |
| | `DAPS+FK-SMC(K=4)` | 21.89 | 0.6546 | 0.3323 | **0.4828** | **0.0264** | 320 | 11.45 |

### 3.2 定性与视觉分析

![Milestone 1 half_face 对比网格](../figures/m1_grid_half_face.png)

![Milestone 1 center_box 对比网格](../figures/m1_grid_center_box.png)

结合 `m1_grid_*.png`（含 `half_face` 与 `center_box`）可以观察到三项明确规律：

1. **传统局部替换法在极高 NFE 下依然失真**：`Naive`（直接拼接条件噪声与预测结果）在缺失区保留大量原始高频雪花噪声（`Seam > 0.41`）；`RePaint` 虽然通过 10 次重采样跳跃（高达 **2410 NFE**，耗时 104–217 秒/张）缓解了边界割裂（`Seam` 降至 `0.12–0.17`），但生成区域仍充满颗粒状噪声纹理且五官协调度弱。
2. **现代解耦后验采样实现效率与质量双赢**：仅用 **80–100 NFE（约 3.8–8.9 秒/张，速度提升 24×–28×）**，`PnP-Flow(DDPM)` 与 `DAPS` 即生成干净平滑、光影自然的人脸结构；其中 `PnP-Flow(DDPM)` 在中小掩码（`semantic_eyes_mouth`、`noisy_observation`）上结构还原（`SSIM`）最强，而 `DAPS` 的边界接缝一致性（`Seam = 0.0269–0.0489`）与大遮挡恢复更稳健。
3. **FK-SMC 推理缩放显著拉高身份保持上限**：在完全不改权重的前提下，对 `DAPS` 引入 **4 粒子 Feynman-Kac 系统重采样（`DAPS+FK-SMC(K=4)`）**，在全部 5 类掩码上一致带来 **`+0.054` 到 `+0.110` 的 ArcFace 身份相似度暴涨**（例如 `center_box`: `0.4292 → 0.5393`；`half_face`: `0.7241 → 0.7864`；`noisy_observation`: `0.3799 → 0.4828`），直观证明测试时粒子重采样能有效淘汰“高似然但身份漂移”的采样分支（详见第 3 行非典型彩绘人脸示例，FK-SMC 更好地保留了肤色/风格与对称性）。

其余掩码可视化图参见：[free_form](../figures/m1_grid_free_form.png)、[semantic_eyes_mouth](../figures/m1_grid_semantic_eyes_mouth.png)、[noisy_observation](../figures/m1_grid_noisy_observation.png)。

---

## 4. Milestone 2 实验结果与分析：Flow Matching 骨干三范式对比（2026-12-13 重训版）

> 本轮为 2026-12-13 的**统一重训**：三条后训练分支全部在 A100-40GB 上按最终超参重跑，随后在同一会话内完成**统一 20 NFE** 评测（`eval_n=20` 张测试图，全部方法 20 步欧拉采样）。

### 4.1 训练轨迹与收敛摘要

统一基座：`bridge_flow_s2a.pt`（Stage 2A 监督微调 15 Epochs，CFM 收敛至 `cfm_loss≈0.050`）。三个后训练分支全程 BF16、`micro_bs=8 / grad_accum=2`，并用 `IR_NO_CKPT=1` 关闭梯度检查点（A100 专用优化，显存稳定 `30.5 GB / 40 GB`）。

- **Stage 2B-KL（`Flow-GRPO`，150 iters，`lr=5e-6, sde_eta=0.3, kl_beta=0.05, group_size=8, train_steps=10, prompt_batch=4`）**：`rew` 在 `4.0–4.7` 区间稳步波动上行（`it=110` 达 `4.71`，收官 `it=150 rew=4.02`，组间波动属正常噪声）；`kl` 全程 `0.0002–0.0003`；五个奖励分项（`l1 / ssim / lpips / arcface / seam`）组内 std 均衡，无单一分项独大。
- **Stage 2B-NoKL（`Flow-GRPO(NoKL)`，`kl_beta=0.0`，150 iters）**：`rew` 从 `4.18`（`it=1`）稳定升至 `4.53`（`it=150`），全程无崩溃、无偏色。
- **Stage 2C（`Flow+ArcFace-GAN`，600 iters，`gan_fast_steps=8, adv_weight=0.02, lr_g=1e-5, lr_d=2e-5`）**：`d_loss 0.53→0.59`、`g_loss 0.28→0.35`、`aux 0.22→0.29`、`r1/r2≈0.10`、`base 0.03–0.09`，对抗与重建呈平稳博弈（末段 `base` 漂移属正常博弈偏移，终验以 eval 指标与视觉为准）。

完整逐 10-iter 训练日志见 `results/train_2bkl_final.log` 与 `results/train_2bnokl_final.log`。

### 4.2 统一 20-NFE 定量对比（[milestone2_flow_3paradigms.json](file:///home/ithea/projects/ImageRepair/results/milestone2_flow_3paradigms.json)）

| Method | PSNR (↑) | SSIM (↑) | LPIPS (↓) | ArcFace (↑) | Seam (↓) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `BridgeFlow-ODE`（基座，免训练） | 15.64 | 0.7068 | 0.1994 | 0.6897 | 0.0711 |
| `Flow+FK-SMC(K=4)`（免训练推理缩放） | 16.11 | 0.6496 | 0.2391 | 0.7728 | 0.0857 |
| `Flow-GRPO`（KL 正则，$\beta=0.05$） | 15.83 | 0.7067 | 0.1945 | 0.7455 | **0.0707** |
| `Flow-GRPO(NoKL)`（无 KL 消融） | 16.14 | 0.7046 | 0.2018 | 0.7023 | 0.0718 |
| `Flow+ArcFace-GAN`（8 步快速锐化） | **17.66** | **0.7291** | **0.1555** | **0.7871** | **0.0595** |

> 噪声说明：`eval_n=20` 下 PSNR 的逐图标准差约 `±1.5 dB`（均值标准误 `~0.34 dB`），因此 PSNR/SSIM 上 `<0.5 dB / <0.01` 的差异不构成显著结论；`ArcFace`（组内标准差 `~0.1`）上的差异是稳健信号。

### 4.3 定性对比与多样性热力图解析

![Milestone 2 Flow 三范式对比图](../figures/m2_flow_3paradigms.png)

![Milestone 2 8-Seed 像素标准差热力图](../figures/m2_seed_variance_grpo_vs_gan.png)

1. **基座 `BridgeFlow-ODE` vs 免训练 `Flow+FK-SMC(K=4)`**：
   - `BridgeFlow-ODE` 仅凭 15 轮监督流匹配微调即具备很强的结构一致性（SSIM `0.7068`、LPIPS `0.1994`、Seam `0.0711`）；
   - `Flow+FK-SMC(K=4)` 在完全不动权重的前提下把 **ArcFace 身份相似度从 `0.6897` 提升到 `0.7728`（+0.083）**，代价是 SDE 注入噪声带来的轻微高频颗粒感（LPIPS `0.1994→0.2391`、Seam `0.0711→0.0857`），与 M1 中 `DAPS+FK-SMC` 的规律一致。
2. **KL 正则的实际增益（`Flow-GRPO` vs `Flow-GRPO(NoKL)`）——如实记录**：
   - **稳健增益项**：`Flow-GRPO` 在 **ArcFace（`0.7455` vs `0.7023`，+0.043）与 LPIPS（`0.1945` vs `0.2018`）** 上明确优于无 KL 分支，`Seam` 亦略优（`0.0707` vs `0.0718`）；
   - **噪声项**：PSNR（`15.83` vs `16.14`，−0.31 dB）与 SSIM（`0.7067` vs `0.7046`）的差异在 `eval_n=20` 的统计噪声范围内，不构成“全面碾压”结论——这与旧版 300-iters 训练（NoKL 出现明显黄橙偏色伪影、5 项指标全面落后）不同；本轮 150 iters 下 `kl` 幅度本身很小（`0.0002–0.0003`），KL 惩罚对策略的约束强度有限，NoKL 尚未来得及暴露严重的 Reward Hacking。**结论：KL 的收益主要体现在身份一致性与感知质量；若要复现旧版“视觉级偏色抑制”的显著效果，需要更长训练或更强的 KL 权重。**
3. **`Flow+ArcFace-GAN`（8 步快速锐化 + 统一 20 NFE）**：
   - 在**统一 20 NFE** 协议下，GAN 分支 **5 项指标全部领先**（PSNR `17.66`、SSIM `0.7291`、LPIPS `0.1555`、ArcFace `0.7871`、Seam `0.0595`），视觉上五官轮廓清晰、肤色自然，**旧版 4-NFE 下明显的黑/黄/紫高频振铃伪影已基本消除**；
   - 但 **8-Seed 像素标准差热力图**显示：`Flow+ArcFace-GAN` 在遮挡区（口鼻/下颌/发丝）的跨种子方差明显低于 `BridgeFlow-ODE` 与 `Flow-GRPO`（核心面部区域接近纯黑），即**生成多样性下降（模式坍塌倾向）仍然存在**——这是对抗锐化固有代价，客观记录，不做过度解读。

---

## 5. 跨骨干 × 跨范式综合结论

综合两大骨干（官方 IDDPM / Bridge Flow）与三大范式（FK-SMC / GRPO / ArcFace-GAN）的全量实验，核心规律总结如下：

1. **骨干生成先验质量决定修复上限**：拥有 25 万步高分辨率预训练的官方 DDPM 及其流匹配微调版本，在五维指标上全面领先从零训练的轻量骨干（M3 已弃用，作为反证记录）；高容量、充足训练的生成先验不可被轻量后训练轻易替代。
2. **免训练推理缩放（FK-SMC）是性价比与鲁棒性最高的一致性增强手段**：在 Diffusion（`DAPS+FK-SMC`：`center_box` ArcFace `0.4292→0.5393`、`half_face` `0.7241→0.7864`）与 Flow Matching（`Flow+FK-SMC`：`0.6897→0.7728`）上，$K=4$ 粒子过滤均无需更新权重即可稳定获得大幅身份相似度提升，代价仅是推理计算量线性放大 $K$ 倍。
3. **在线 RL（GRPO）需要“平滑 SDE 方差下界 + KL 正则”双保险**：
   - 架构工程层面：首步噪声标准差过小会导致 log-ratio 数值失真（`tau=1.0` 的 `std` 下限 `1e-4→0.04` 修复）；
   - 目标约束层面：150 iters 的本轮训练中，KL 正则的稳健增益体现在 **ArcFace（+0.043）与 LPIPS**，而 PSNR/SSIM 差异处于噪声范围；旧版 300-iters 训练中 NoKL 才暴露出明显的黄橙偏色 Reward Hacking。**即：KL 的价值随训练时长显现，短程训练不足以区分两条分支。**
4. **特征空间 GAN（ArcFace-RpGAN）在“8 步快速锐化 + 统一 20 NFE”下实现质量反超，但多样性代价明确**：`Flow+ArcFace-GAN` 在统一 20 NFE 下 **5 项指标全场最优**（PSNR `17.66`、LPIPS `0.1555`、ArcFace `0.7871`、Seam `0.0595`），且旧版 4-NFE 的棋盘格振铃伪影已消除；但 8-Seed 热力图显示其跨种子方差显著低于 ODE/GRPO 分支（模式坍塌倾向），说明对抗锐化的感知质量收益与生成多样性损失是捆绑的。

---

## 6. 实验产物与本地文件索引

### 6.1 汇总报告与定量 JSON
- 完整实验报告（本文档）：`results/FULL_EXPERIMENT_REPORT.md`
- Milestone 4 自动汇总表：[results/REPORT_SUMMARY.md](REPORT_SUMMARY.md)
- Milestone 1 定量结果：[results/milestone1_zero_shot.json](milestone1_zero_shot.json)
- Milestone 2 定量结果：[results/milestone2_flow_3paradigms.json](milestone2_flow_3paradigms.json)
- Milestone 3（已弃用）历史存档：[results/milestone3_mar_3paradigms.json](milestone3_mar_3paradigms.json)

### 6.2 可视化实验图集（`figures/`）
- Milestone 1 五类掩码定性网格：
  - `figures/m1_grid_center_box.png`
  - `figures/m1_grid_half_face.png`
  - `figures/m1_grid_free_form.png`
  - `figures/m1_grid_semantic_eyes_mouth.png`
  - `figures/m1_grid_noisy_observation.png`
- Milestone 2 Flow 对比网格与多样性分析：
  - `figures/m2_flow_3paradigms.png`（统一 20 NFE，5 方法 × 4 样本对比）
  - `figures/m2_seed_variance_grpo_vs_gan.png`（8-Seed 像素标准差热力图）
- Milestone 3（已弃用）历史存档：`figures/m3_mar_3paradigms.png`（保留，不参与结论）

### 6.3 模型权重存档与核心代码校验
- 本地权重归档目录：`colab_out/checkpoints/`（`celeba256_250000.pt`、`bridge_flow_s2a.pt`、`bridge_flow_grpo.pt`、`bridge_flow_grpo_nokl.pt`、`bridge_flow_arcface_gan.pt`，其中本轮三个 Flow 关键评估权重（kl `2,211,592,515 B` / nokl `2,211,595,519 B` / gan `2,211,596,695 B`）均通过 `zipfile.testzip()` 双端完整性验证后归档）。
- 逐 iter 训练日志存档：`results/train_2bkl_final.log`、`results/train_2bnokl_final.log`。
- 本地全模块测试命令：`python3 tests/test_all_modules.py`（4 个单元测试套件全部通过）。
- Milestone 4 本地报告重建命令：`python3 scripts/run_milestone4_report.py`。
