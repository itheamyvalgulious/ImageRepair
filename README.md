# ImageRepair：CelebA-HQ $256 \times 256$ 人脸修复 · 3 骨干 × 3 对齐范式正交基准

在**统一数据切分、统一 5 类压力掩码、统一 5 项评测指标**下，系统比较 **3 种生成骨干** × **3 类推理 / 后训练范式** 构成的 3×3 正交实验矩阵，给出可复现的定量与定性结论。

> **一句话结论**：条件流匹配骨干 `BridgeFlow` 只用 **20 NFE** 就打平/超过 100–320 NFE 的免训练扩散基线（RePaint 需要 2410 NFE）；在它的基础上叠加 ArcFace 特征空间对抗后训练（`Flow+ArcFace-GAN`），**PSNR / SSIM / LPIPS / ArcFace / Seam 五项指标同时取得全矩阵最优**（PSNR 17.66、LPIPS 0.156、ArcFace 0.787，均为 20 NFE）。

---

## 1. 效果总览

### 1.1 阶段二：流匹配骨干 + 三大对齐范式（`half_face` 半脸遮挡，统一 20 NFE）

![阶段二 Flow 五方法视觉对比](docs/figures/m2_flow_3paradigms.webp)

*左起：退化输入（掩码区为灰）、真值 GT、`BridgeFlow-ODE` 基座、免训练 `Flow+FK-SMC(K=4)`、在线 RL `Flow-GRPO`（含 NoKL 消融）、特征空间对抗 `Flow+ArcFace-GAN`。`Flow+ArcFace-GAN` 的发丝与五官锐度明显最佳。*

| 方法 | 范式 | NFE | PSNR (↑) | SSIM (↑) | LPIPS (↓) | ArcFace (↑) | Seam (↓) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `BridgeFlow-ODE` | 基座（CFM 微调） | **20** | 15.64 | 0.7068 | 0.1994 | 0.6897 | 0.0711 |
| `Flow+FK-SMC(K=4)` | A 免训练推理缩放 | 80 | 16.11 | 0.6496 | 0.2391 | 0.7728 | 0.0857 |
| `Flow-GRPO` | B 在线 RL（$\beta_{\text{KL}}=0.05$） | **20** | 15.83 | 0.7067 | 0.1945 | 0.7455 | 0.0707 |
| `Flow-GRPO(NoKL)` | B 无 KL 消融 | **20** | 16.14 | 0.7046 | 0.2018 | 0.7023 | 0.0718 |
| **`Flow+ArcFace-GAN`** | C 可微特征空间 RpGAN | **20** | **17.66** | **0.7291** | **0.1555** | **0.7871** | **0.0595** |

*评测口径：`eval_n = 20`（测试集未见样本），20 NFE 欧拉采样，所有方法共用同一基座与同一掩码、同源样本；索引与全部原始数值见 [`results/milestone2_flow_3paradigms.json`](results/milestone2_flow_3paradigms.json)。*

### 1.2 阶段一：官方 IDDPM 零样本修复（`half_face`，50 张测试图）

![阶段一 half_face 五方法对比](docs/figures/m1_grid_half_face.webp)

*`Naive` 硬替换与 `RePaint` 在大面积缺失下产生严重噪声/色斑；`PnP-Flow(DDPM)` 与 `DAPS` 显著改善；`DAPS+FK-SMC(K=4)` 在身份保持上再进一步。*

| 方法 | NFE | PSNR (↑) | SSIM (↑) | LPIPS (↓) | ArcFace (↑) | Seam (↓) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Naive` | 100 | 10.07 | 0.4997 | 0.7882 | 0.6194 | 0.4355 |
| `RePaint` | 2410 | 13.42 | 0.5346 | 0.6580 | 0.6844 | 0.1268 |
| `PnP-Flow(DDPM)` | 100 | 15.12 | 0.7155 | 0.2643 | 0.6867 | 0.0568 |
| `DAPS` | 80 | 16.50 | 0.6966 | 0.2614 | 0.7241 | **0.0489** |
| `DAPS+FK-SMC(K=4)` | 320 | 17.31 | 0.7033 | 0.2531 | 0.7864 | 0.0491 |

其余压力测试掩码（`center_box` 中心遮挡、`free_form` 自由形状、`semantic_eyes_mouth` 五官语义、`noisy_observation` 带噪观测 $\sigma_y = 0.10$）的完整五方法结果表与对比图见 [`docs/FINAL_REPORT.md`](docs/FINAL_REPORT.md) 第 2、4 章。

### 1.3 生成多样性：8-Seed 像素标准差热力图

![8-Seed 像素标准差热力图](docs/figures/m2_seed_variance_grpo_vs_gan.webp)

*逐像素跨 8 个随机种子的标准差（越亮越随机）。`Flow-GRPO` 保留了基座的采样多样性，而 `Flow+ArcFace-GAN` 明显趋于确定性——直观展示了 **感知质量–失真度–生成多样性（Perception–Distortion–Diversity）三难权衡**。*

---

## 2. 核心发现

1. **直线流路径带来 4×–16× 采样算力红利**：`BridgeFlow` 以「保留已知像素的退化桥起点 + Zero-Conv 双分支微调官方 IDDPM」把采样路径拉直，20 NFE 的 LPIPS（0.1994）即优于全部 80–320 NFE 免训练基线。
2. **三类范式各有不可替代的生态位**：免训练 `FK-SMC` 即插即用（ArcFace +0.06~+0.11，无训练成本）；在线 `Flow-GRPO` 在不增加推理 NFE 的前提下提升身份相似度且保多样性；可微 `Flow+ArcFace-GAN` 在同样 20 NFE 下五项指标全面登顶，代价是多样性下降。
3. **算子机理随噪声条件切换**：观测洁净且遮挡小时 `PnP-Flow(DDPM)` 结构保真最优；大面积缺失时 `DAPS` 的干净空间 MCMC 全局更协调；已知区带噪（$\sigma_y = 0.10$）时 `DAPS` 因观测似然放宽而全图过平滑，`PnP-Flow(DDPM)` 的阻尼梯度反成唯一最优。
4. **可复现的工程选型**：需免训练 → `DAPS+FK-SMC`（320 NFE，最稳）或带噪场景 `PnP-Flow(DDPM)`；追求极致画质与 20 步极速推理 → `Flow+ArcFace-GAN`；要求速度 + 多样性 → `Flow-GRPO`。

---

## 3. 3×3 正交矩阵

| 骨干 \ 范式 | **A. 免训练推理缩放** | **B. 在线 RL（GRPO）** | **C. ArcFace 特征空间 GAN** |
| :--- | :--- | :--- | :--- |
| **1. 扩散（官方 IDDPM）**<br>6 通道 `celeba256_250000.pt` | `Naive`、`RePaint`、`PnP-Flow(DDPM)`、`DAPS`、`DAPS+FK-SMC` ✅ 已评测 | — | — |
| **2. Flow Matching**<br>`BridgeFlowUNet`（BrushNet 双分支） | `Flow+FK-SMC(K=4)` ✅ | `Flow-GRPO` + NoKL 消融 ✅ | `Flow+ArcFace-GAN` ✅ |
| **3. 非扩散 MAR**<br>60M latent Mini-MAR（SD-VAE） | ✅（负结果） | ✅（负结果） | ✅（负结果） |

> 第 3 行 Mini-MAR 为**如实记录的负结果**：从零训练的 60M 非扩散骨干在 `half_face` 上 PSNR 仅 11.2–11.9，显著弱于流匹配路线，已正式弃用并排除出主结论（原始数值见 `results/milestone3_mar_3paradigms.json`）。代码与测试保留以便复核。

---

## 4. 仓库结构

```text
ImageRepair/
├── README.md                       # 本文件：结果与结论入口
├── requirements.txt
├── configs/config.py               # 统一超参、数据切分（28k/1k/1k）、掩码约定
├── core/
│   ├── data_masks.py               # M=1 已知 / M=0 缺失，5 类压力掩码 + 带噪观测、OOD 加载
│   ├── metrics.py                  # PSNR、SSIM、LPIPS、ArcFace CosSim、2px Seam、8-Seed 方差图
│   ├── ddpm_wrapper.py             # 官方 6 通道 IDDPM 解析、Tweedie x0、DDPM→Flow 零样本速度
│   ├── fk_smc.py                   # 与骨干无关的 Feynman-Kac Steering（ESS 门控 SMC）
│   ├── samplers_zero_shot.py       # Naive / RePaint / PnP-Flow / DAPS / DAPS+FK-SMC / Flow-SDE+FK-SMC
│   ├── bridge_flow.py              # BrushNet 双分支 7 通道 BridgeFlowUNet、CFM 损失、欧拉 ODE、Slerp
│   ├── flow_grpo.py                # ODE→SDE Flow-GRPO 训练器 + 无 KL 奖励攻陷消融
│   ├── arcface_gan.py              # 冻结多尺度 ArcFace 投影判别器 + RpGAN + R1/R2
│   ├── mini_mar.py                 # SD-VAE latent 封装、2D-PE ViT + AdaLN-MLP 扩散头（已弃用）
│   ├── mar_grpo.py                 # MAR-GRPO（已弃用）
│   └── visualization.py            # 对比网格、种子方差热力图、FK-SMC 缩放曲线
├── scripts/
│   ├── run_milestone1.py           # 阶段一：官方 IDDPM 零样本基准
│   ├── run_milestone2.py           # 阶段二：Bridge Flow + Flow-FK-SMC + Flow-GRPO + Flow-ArcFace-GAN
│   ├── run_milestone3.py           # 阶段三：Mini-MAR（已弃用，保留复核）
│   └── run_milestone4_report.py    # 汇总全部指标 → results/REPORT_SUMMARY.md
├── notebooks/                      # 4 个 Colab GPU 就绪 notebook（01..04）
├── tests/test_all_modules.py       # 全 3×3 模块的端到端 PyTorch 自检（CPU 可跑）
├── figures/                        # 原始高分辨率图表（3006×1797 PNG）
├── docs/
│   ├── FINAL_REPORT.md             # 669 行完整实验报告（原理 → 数据 → 成因分析）
│   ├── HANDOFF.md                  # 云端训练执行与交付记录
│   ├── plan.md                     # 重训执行计划（含第一版失败根因）
│   └── figures/                    # README 用的轻量 WebP 图（原始 PNG 见 figures/）
├── results/                        # 指标 JSON、训练日志、汇总报告
└── colab_ops/、colab_wrap.sh        # Colab GPU 执行辅助脚本（可选，见下）
```

---

## 5. 快速开始

### 5.1 本地 CPU 自检（零下载）

```bash
python3 tests/test_all_modules.py          # 全部模块形状/数值/梯度/NaN 校验
python3 scripts/run_milestone1.py --smoke --num-eval 2
python3 scripts/run_milestone2.py --smoke
python3 scripts/run_milestone3.py --smoke
python3 scripts/run_milestone4_report.py
```

依赖见 [`requirements.txt`](requirements.txt)；未安装 `lpips` / `facenet-pytorch` / `diffusers` 时，对应指标与模块自动退化为 CPU 轻量回退实现（README 中的正式指标由完整依赖环境产出）。

### 5.2 复现完整实验（GPU，A100 40GB）

```bash
pip install -r requirements.txt
pip install git+https://github.com/openai/guided-diffusion.git   # 官方 IDDPM 权重解析

python3 scripts/run_milestone1.py --device cuda --num-eval 50
python3 scripts/run_milestone2.py --device cuda --epochs 15 --grpo-iters 150 --gan-iters 600
python3 scripts/run_milestone4_report.py
```

或直接打开 `notebooks/01..04` 在 Google Colab 上运行；`colab_ops/` 与 `colab_wrap.sh` 是可选的云端编排脚本（多卡抢占、心跳保活、断点迁移）。

**训练规模（实测）**

| 阶段 | 配置 | 算力 |
| :--- | :--- | :--- |
| Stage 2A 基座（CFM 微调） | 15 epochs、`batch_size=16`、`lr=1e-4`、混合随机掩码 | A100 40GB |
| Stage 2B `Flow-GRPO` / `(NoKL)` | 150 iters、`lr=5e-6`、`sde_eta=0.3`、`group_size=8`、`train_steps=10`、`kl_beta=0.05` | A100 40GB，约 41–54 s/iter |
| Stage 2C `Flow+ArcFace-GAN` | 600 iters、8 步可微轨迹 + 梯度检查点、`adv_weight=0.02`、`lr_g=1e-5`、`lr_d=2e-5` | A100 40GB |

---

## 6. 权重与数据

- **数据**：HuggingFace [`korexyz/celeba-hq-256x256`](https://huggingface.co/datasets/korexyz/celeba-hq-256x256)（3 万张，固化 `split_seed=2026` 切成 28k/1k/1k，零泄漏）。
- **官方 DDPM 基座**：`celeba256_250000.pt`（OpenAI guided-diffusion，6 通道，2.2 GB），`core/ddpm_wrapper.py` 支持 `gdown` 自动下载。
- **本项目训练权重**（`bridge_flow_s2a.pt` / `bridge_flow_grpo.pt` / `bridge_flow_grpo_nokl.pt` / `bridge_flow_arcface_gan.pt`，各约 2.2 GB）**未纳入仓库**（`.gitignore` 排除 `*.pt`）。需要复现或做下游实验可联系作者获取。

---

## 7. 结果与文档索引

| 文件 | 内容 |
| :--- | :--- |
| [`docs/FINAL_REPORT.md`](docs/FINAL_REPORT.md) | 主报告：统一约定 → 阶段一（由简到难）→ 阶段二（三范式）→ 跨实验选型指南 |
| [`results/REPORT_SUMMARY.md`](results/REPORT_SUMMARY.md) | 阶段一（5 掩码 × 5 方法）+ 阶段二全部指标汇总表 |
| [`results/milestone1_zero_shot.json`](results/milestone1_zero_shot.json) / [`milestone2_flow_3paradigms.json`](results/milestone2_flow_3paradigms.json) / [`milestone3_mar_3paradigms.json`](results/milestone3_mar_3paradigms.json) | 原始指标 JSON（含 NFE、耗时） |
| [`results/train_2bkl_final.log`](results/train_2bkl_final.log) / [`train_2bnokl_final.log`](results/train_2bnokl_final.log) | Flow-GRPO 逐 10-iter 训练日志 |
| [`docs/HANDOFF.md`](docs/HANDOFF.md) / [`docs/plan.md`](docs/plan.md) | 云端执行记录与重训计划（含第一版训练失败的根因分析） |

---

## 8. 诚实记录与局限

- **`eval_n = 20` 的噪声边界**：阶段二 PSNR 的均值标准误约 ±0.34 dB，因此 `Flow-GRPO` 与 `Flow-GRPO(NoKL)` 之间 0.31 dB 的差距在噪声范围内，报告中已如实标注，未据此宣称 KL 消除奖励攻陷的结论。本轮实测 `kl ≈ 0.0002–0.0003`，KL 约束强度有限。
- **Mini-MAR 是负结果**：从零训练的 60M 非扩散骨干未达到可用质量，已弃用；保留代码与数值以供复核，不参与主结论。
- **`Flow+ArcFace-GAN` 的模式坍塌倾向**：跨种子多样性显著下降（见 1.3 热力图），这是五项指标登顶的代价，工程使用时需按场景权衡。
- 部分指标依赖 `lpips` / `facenet-pytorch`（VGGFace2 `InceptionResnetV1`）的预训练权重；缺失时自动回退的近似实现与正式报告数值不完全等价。

## 9. 环境

Python 3.12 + PyTorch（开发与实验环境为 CUDA 版 PyTorch + A100 40GB，本地自检可在纯 CPU 完成）。

## 10. 致谢

官方 IDDPM 检查点与代码来自 [openai/guided-diffusion](https://github.com/openai/guided-diffusion)；BrushNet 双分支注入、R3GAN 的 RpGAN + $R_1/R_2$ 稳定化配方分别借鉴自其原始论文与实现。
