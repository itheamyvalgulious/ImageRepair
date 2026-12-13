# ImageRepair 修复与重训执行计划（独立可执行版 `plan.md`）

> **致接手执行的 Agent**：本文档为完全脱离原对话上下文的**自包含执行规范**。请严格按本文档的目录结构、代码修改清单、本地验证、Colab 认证与多卡并行规范、巡检门槛及最终验收标准执行。**未列出的旧路线与旧权重不得混用。**

---

## 1. 任务目标与最终路线决策

- **工作目录**：`/home/ithea/projects/ImageRepair`
- **数据集**：HuggingFace `korexyz/celeba-hq-256x256`（`train=28000 / val=1000 / test=1000`，`split_seed=2026`，掩码约定严格为 `M=1` 已知可见，`M=0` 缺失待补）。
- **最终保留与弃用决策**：
  1. **Milestone 1（官方 IDDPM 零样本评测）**：**已完整跑通并定稿**，无需重跑。
  2. **Milestone 2（Bridge Flow 基座 + 3 范式对齐）**：
     - **Stage 2A（15 epochs CFM 监督微调）**：**已训练完成并校验通过，严禁重训**，直接复用本地 `colab_out/checkpoints/bridge_flow_s2a.pt`（`2,211,590,163` bytes，`zipfile.testzip()` 无错误）。
     - **Stage 2B（`Flow-GRPO` 有 KL + `Flow-GRPO(NoKL)` 消融）与 Stage 2C（`Flow+ArcFace-GAN`）**：此前第一版训练失败源于**代码/损失/步数设计缺陷**而非机制本身不可行。本次任务核心目标是**补完代码修复 → 本地校验 → Colab 多卡并行重训 2B-KL / 2B-NoKL / 2C → 统一 20 NFE 公平评测 → 视觉与定量双验收 → 更新最终报告**。
  3. **Milestone 3（Mini-MAR 路线）**：**已正式弃用**。不再训练、不再修复，也不再纳入最终对比报告。

---

## 2. 当前本地文件与资产盘点（2026-12-12 现状）

| 类别 | 本地路径 | 状态与用途 |
| :--- | :--- | :--- |
| **Colab 本地 ADC 认证** | `/home/ithea/projects/ImageRepair/colab_wrap.sh` + `/home/ithea/projects/ImageRepair/.colab_auth/` | **强制使用此包装脚本访问 Colab**，严禁使用宿主机默认 Google OAuth 账号 |
| **M1 结果（定稿）** | `/home/ithea/projects/ImageRepair/results/milestone1_zero_shot.json`<br>`/home/ithea/projects/ImageRepair/figures/m1_grid_*.png` | 已完成（50 张测试图 × 5 种掩码），直接保留 |
| **M2 基座权重（复用）** | `/home/ithea/projects/ImageRepair/colab_out/checkpoints/bridge_flow_s2a.pt`<br>`/home/ithea/projects/ImageRepair/colab_out/checkpoints/celeba256_250000.pt` | `bridge_flow_s2a.pt` (`2.1G`, `2211590163` bytes) 直接上传到新 Colab 会话作为 Stage 2B/2C 与 Eval 起点 |
| **M2 第一版失败权重（已归档）** | `/home/ithea/projects/ImageRepair/colab_out/checkpoints_v1_backup/` | 仅作历史对照备份；**严禁**复制到新版训练目录或混入新版 Eval |
| **M2 第一版对比基线数值** | `BridgeFlow-ODE`（`half_face` 20 NFE, 20 张测图）：PSNR `15.73`, SSIM `0.7076`, LPIPS `0.1900`, ArcFace `0.7118`, Seam `0.0719`<br>`Flow+FK-SMC(K=4)`（`half_face` 80 NFE）：PSNR `15.95`, SSIM `0.6469`, LPIPS `0.2373`, ArcFace `0.7838`, Seam `0.0850` | 第一版失败项：`Flow-GRPO`（PSNR `15.08`, 整体偏粉）、`Flow-GRPO(NoKL)`（PSNR `14.53`, 黄橙涂抹）、`Flow+ArcFace-GAN(4NFE)`（PSNR `14.78`, 边缘霓虹伪影 + 模式坍塌）。新版必须从根本上解决这些问题。 |

---

## 3. 根因总结与代码状态（已落盘改动 vs 仍需补改的 5 项）

### 3.1 第一版训练失败的代码根因

1. **Stage 2B (`Flow-GRPO`) 偏粉 + 指标倒退根因**：
   - **Reward 缺失颜色/像素保真项**：原 `composite_reward` 仅有 `lpips + 1.5*arcface - 0.5*seam`，人脸识别与 AlexNet 特征对低频肤色漂移不敏感，导致模型在提升局部纹理/身份时把缺失区漂成粉色或橙色。
   - **KL 量级缩水近 100 万倍**：原实现把 `log_prob` 除以缺失像素数 `n_miss` 后再套用 `exp(ref - new) - (ref - new) - 1`，KL 项呈 $O(1/n_{\text{miss}}^2)$ 衰减（实测仅有 `~1e-4`），乘以 `0.04` 后约束实质失效。
   - **单图更新噪声过大 + 步数/噪声失配**：原 `train_step` 每轮仅看 1 张图（`assert y.shape[0] == 1`）即更新 550M UNet；且 rollout 噪声 `sde_eta=0.7` 过大、`lr=2e-5` 过高。
2. **Stage 2C (`Flow+ArcFace-GAN`) 边缘霓虹伪影 + 模式坍塌根因**：
   - **在生成图 `x_fake` 上只挂了 GAN 判别损失**：原代码把 `base_cfm`（随机时间步速度回归）和 `loss_g_adv`（冻结 `facenet_vggface2` 特征空间 RpGAN）分开，**4 步生成结果 `x_fake` 没有任何直接像素 L1 / LPIPS / Seam 约束**，`adv_weight=0.1` 远大于 `base_cfm (~0.03)`，导致判别器主导并在掩码边缘刷出红黄/紫黑棋盘格伪影且坍塌为平均脸。
   - **评测步数未控制变量**：原配置将 GAN 评测设成 `gan_fast_steps=4`（4 NFE）而 ODE 与 GRPO 评测用 `20 NFE`，同时改变了推理步数与后训练范式，无法公平对比范式优劣。

---

### 3.2 已完成并落盘到本地代码中的修改（执行前请只读核对，勿重复覆写）

以下修改**已经写入**本地仓库，接手后可直接 `read_file` 复核：

1. `/home/ithea/projects/ImageRepair/core/bridge_flow.py`（L157–218）：
   - 首步 $\tau=1.0$ 时 `tau*(1-tau)` 下界已从 `1e-4` 修正为 `0.04`（防止首步 `std` 过小导致 `kl=1.0001` 饱和）。
   - 新增 `bridge_flow_sde_step_logprob_and_v(...)` 返回 `(log_prob, v, std)`。
2. `/home/ithea/projects/ImageRepair/core/metrics.py`（L189–249）：
   - 新增可微 `compute_lpips_diff(...)`（不加 `@torch.no_grad()`，允许在 Stage 2C 通过 `x_fake` 反传 LPIPS 梯度）；`compute_lpips` 改为在 `no_grad` 下复用它。
   - `composite_reward` 已补齐 `masked_l1`、`global_l1` 与 `compute_ssim`，默认权重为 `{"l1": 1.5, "ssim": 1.0, "lpips": 1.5, "arcface": 1.5, "seam": 1.0}`。
3. `/home/ithea/projects/ImageRepair/core/flow_grpo.py`（全文件 1–137 行）：
   - KL 已替换为**逐缺失像素精确解析高斯 KL**：`0.5 * ((dt / step_std) ** 2) * (((v_pol - v_ref) ** 2) * missing).sum(...) / n_miss`，零方差、$O(1)$ 合理量级。
   - `train_step` 已新增 `zero_grad: bool = True`, `step_opt: bool = True`, `loss_scale: float = 1.0` 支持多图梯度累积。
   - 默认超参已改为 `lr=5e-6`, `sde_eta=0.3`, `kl_beta=0.05`。
4. `/home/ithea/projects/ImageRepair/core/arcface_gan.py`（L117–188）：
   - `ArcFaceGANTrainer.train_step` 已新增 `aux_fake_loss_fn=None` 参数，可在 `x_fake` 上把 `adv_weight * loss_g_adv + aux_fake_loss_fn(x_fake)` 一次反传，并记录 `"aux_loss"`。
5. `/home/ithea/projects/ImageRepair/configs/config.py`（L74–92）：
   - 已更新 `grpo_sde_eta=0.3`, `grpo_kl_beta=0.05`, `grpo_lr=5e-6`, `reward_weights={"l1": 1.5, "ssim": 1.0, "lpips": 1.5, "arcface": 1.5, "seam": 1.0}`，`gan_lr_g=1e-5`, `gan_lr_d=2e-5`, `gan_adv_weight=0.02`。
6. `/home/ithea/projects/ImageRepair/scripts/run_milestone2.py`（L215–295, L374–395）：
   - `2B-KL` 与 `2B-NoKL` 已支持 `prompt_batch=4` 梯度累积（每次迭代采样 4 张不同图 × 8 轨迹 = 32 条轨迹再 `step`），打印间隔已设为每 `10` iter、断点保存已设为每 `25` iter。
   - `2C` 已接入 `aux_fake`。

---

### 3.3 接手后必须补完的 5 项剩余代码改动（开工前完成）

请按用户最终确认的方案，精准完成以下 **5 项改动**：

1. **`configs/config.py`（L92）— 将 Stage 2C 训练展开步数从 `4` 改为 `8`**：
   - 把 `gan_fast_steps: int = 4` 改为 `gan_fast_steps: int = 8`（`gan_iters` 运行 `--gan-iters 600`，`torch_ckpt` 下 8 步显存几乎不增，单步截断误差减半）。
2. **`scripts/run_milestone2.py`（L374–382）— 精简并锁定 Stage 2C `aux_fake` 权重**：
   - 因为已知区已强替换为真值 `y`，`l1_glob` 与 `l1_miss` 线性冗余；按确认方案去掉 `l1_glob`，把 `aux_fake` 设为**均衡版本**：
     ```python
     def aux_fake(xf, xb=xb, mb=mb):
         miss = 1.0 - mb
         n_miss = (miss.sum(dim=(1, 2, 3)) * xf.shape[1]).clamp(min=1.0)
         l1_miss = ((xf - xb).abs() * miss).sum(dim=(1, 2, 3)) / n_miss
         lp = evaluator.compute_lpips_diff(xf, xb)
         sm = compute_seam_error(xf, mb)
         return (1.0 * l1_miss + 1.0 * lp + 0.5 * sm).mean()
     ```
     （与 `1.0 * base_cfm` 和 `0.02 * RpGAN` 联合优化）。
3. **`scripts/run_milestone2.py`（L413, L432, L445, L449）— 统一全部评测为 `eval_steps`（`20 NFE`）**：
   - 控制变量，消除速度差异对范式对比的干扰：
     - 将 `"Flow+ArcFace-GAN(4NFE)"` 标签统一改为 `"Flow+ArcFace-GAN"`；
     - 第 432 行与第 445 行的 `sample_bridge_flow_ode(bf_gan, ..., num_steps=...)` **全部从 `fast_steps` 改为 `eval_steps`**（与 `BridgeFlow-ODE`、`Flow-GRPO`、`Flow-GRPO(NoKL)` 保持完全一致的 **20 NFE**）。
4. **`core/metrics.py` + `core/flow_grpo.py` + `scripts/run_milestone2.py` — 打印 GRPO Reward 分项均值与组内标准差**：
   - 在 `InpaintingEvaluator` 新增 `composite_reward_detailed(...)`（或扩展 `composite_reward(..., return_components=False)`），在返回总 `reward [G]` 的同时给出各分项（`l1_term`, `ssim`, `lpips_term`, `arcface`, `seam`）的批内均值与**组内标准差（std，这才是真正决定 GRPO 梯度权重的量）**；
   - 让 `FlowGRPOTrainer.train_step` 记录并在 `run_milestone2.py` 的 `[M2-2B-KL]` / `[M2-2B-NoKL]` 日志中每 10 iter 打印各分项均值与 std，便于在 **10 分钟巡检**时直接检查是否出现某一项方差碾压或偏色苗头。
5. **`scripts/run_milestone4_report.py` — 弃用 Milestone 3（MAR）输出**：
   - 更新 `scripts/run_milestone4_report.py`（例如注释或跳过 `milestone3_mar_3paradigms.json`，并同步更新标题/说明），确保生成的 `results/REPORT_SUMMARY.md` 仅汇总 **Stage 1（Official DDPM）** 与 **Stage 2（Flow Matching）**。

---

## 4. 本地验证步骤（上云前必过）

本地系统 Python 默认未安装 `matplotlib`，但核心 PyTorch 模块均可运行：

1. **语法编译检查**：
   ```bash
   cd /home/ithea/projects/ImageRepair
   python3 -m py_compile configs/config.py core/metrics.py core/bridge_flow.py core/flow_grpo.py core/arcface_gan.py scripts/run_milestone2.py scripts/run_milestone4_report.py
   ```
2. **全套单元测试**：
   ```bash
   python3 tests/test_all_modules.py
   ```
   须输出 `ALL 3x3 ORTHOGONAL MODULE TESTS PASSED!`。
3. **CPU 修复路径与新日志 Sanity Check**：
   - 在 CPU 上用 `TinyUNet6Ch(16)` + `BridgeFlowUNet` + `InpaintingEvaluator(allow_fallback=True)` 运行 3 步带 `prompt_batch` 累积的 `FlowGRPOTrainer.train_step` 和 2 步带 `aux_fake_loss_fn` 的 `ArcFaceGANTrainer.train_step`，确认：
     - 梯度与全部返回值有限（无 NaN/Inf）；
     - `FlowGRPOTrainer` 从第 2 步起 `kl_div > 0`（精确解析 KL 生效），且能正常输出 reward 分项均值与组内 std；
     - `ArcFaceGANTrainer` 返回 `aux_loss > 0`、`base_loss > 0`。

---

## 5. Google Colab 操作规范与多卡并行重训方案

### 5.1 认证、环境变量清理与 CLI 用法（强制规则）

- **环境清理**：执行任何 Colab 命令前必须先清除本地 RPC 代理和证书环境变量，并在 `run_command` 工具中设置 `BypassSandbox: true`：
  ```bash
  unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy SSL_CERT_FILE REQUESTS_CA_BUNDLE CURL_CA_BUNDLE
  ```
- **认证隔离**：一切 Colab 操作必须通过 `/home/ithea/projects/ImageRepair/colab_wrap.sh` 执行（其固定使用 `.colab_auth/colab_adc_credentials.json` 与 `.colab_auth/sessions.json`），**禁止**直接裸调用 `~/.local/bin/colab`。
- **正确子命令**（实测确认：没有 `create` / `quota` 命令）：
  - 查看会话：`/home/ithea/projects/ImageRepair/colab_wrap.sh sessions`
  - 查看状态：`/home/ithea/projects/ImageRepair/colab_wrap.sh status -s <session>`
  - 申请 GPU：`/home/ithea/projects/ImageRepair/colab_wrap.sh new -s <session> --gpu <A100|L4>`
  - 执行 Python 脚本：`/home/ithea/projects/ImageRepair/colab_wrap.sh exec -s <session> --timeout 90 -f /tmp/script.py`
  - 停止会话：`/home/ithea/projects/ImageRepair/colab_wrap.sh stop -s <session>` 或 `stop --all`
  - 猎取 A100：可参考/调用 `/home/ithea/projects/ImageRepair/colab_ops/a100_hunter.sh <session>`（注意：猎到后需停掉其自带的 3h `keepalive_a100.py`，改用下文的 **50s 短 cell 心跳**）。
- **SSH 别名**：如需新增 SSH 别名，按 `~/.ssh/config` 约定写入：
  ```text
  Host colab-<session>
      User root
      ProxyCommand /home/ithea/projects/ImageRepair/colab_wrap.sh ssh --proxy-mode -s <session>
      StrictHostKeyChecking no
      UserKnownHostsFile /dev/null
  ```

### 5.2 六条防踩坑铁律（务必遵守）

1. **SSH/Rsync 前必查 `sessions` / `status`**：因为 `colab ssh --proxy-mode -s <name>` 在目标会话已死时会自动新建空白 CPU VM，因此每次 SSH 或 Rsync 前必须先检查 `/home/ithea/projects/ImageRepair/colab_wrap.sh status -s <session> | grep -q "Status:"`。
2. **禁止对同一会话并发多条 SSH**：同一运行时上存在两条 SSH 会直接报 `HTTP 429` 失败（可用 `colab_wrap.sh exec -f ...` 只读查看日志，不要和长 `rsync` 抢 SSH）。
3. **50s 短 cell 心跳保活**：Colab 30 分钟以上长 cell 会因 WebSocket 断连而在 ~90 分钟被判定空闲回收；务必为每个活跃 GPU 启动本地后台循环，每 ~60s 跑一次 `--timeout 90` 的短 `exec`（45s python sleep + tail 一行训练日志，`rc=0` 正常退出）。注意所有本地 `pkill -f` 必须用 `[r]un_hb_` 方括号技巧避免误杀自身。
4. **大文件传输必须带断点续传与充分重试间隔**：统一使用：
   `rsync -a --partial-dir=.rsync-partial -e "ssh -o ConnectTimeout=25 -o ServerAliveInterval=20 -o ServerAliveCountMax=3"`
   至少 6 次重试，失败后 `sleep 15`（躲过偶发 `SSLEOFError` 网络抖动）。
5. **严禁训练中后台并发拷贝正在写入的 `.pt`**：此前曾因后台 `sync_out` 每 180s 拷贝时撞上 `torch.save` 写盘导致 `bridge_flow_grpo_nokl.pt` 被截断 50MB。**解决方式**：训练脚本运行期间不做后台 `cp` 正在更新的最终模型权重；只在训练进程 `rc=0` 退出后再拷贝或直接从 `/content/work/code/checkpoints/` 拉取。
6. **双端 `testzip()` 校验后才能停机**：任何 `.pt` 权重拉回本地后，必须同时在远程与本地执行 `python3 -c 'import zipfile; assert zipfile.ZipFile(p).testzip() is None'` 确认压缩目录完整，**然后**才允许停止对应 Colab 会话！

### 5.3 多卡并行训练拓扑与推荐参数

优先尝试申请 **2–3 张 GPU（A100 优先，L4 兜底）** 并行执行三大分支（复用 `bridge_flow_s2a.pt`）：

| 并行分支 | 运行参数 | 等效规模 | 预计耗时参考 | 输出权重 |
| :--- | :--- | :--- | :--- | :--- |
| **GPU 1: Stage `2B-KL`** | `--only-stage 2b_kl --grpo-iters 150 --gan-iters 600` | `150 iters × 4 图 × 8 轨迹 = 4,800` 条轨迹（总轨迹量为第一版的 2 倍，覆盖 600 张不同训练图） | A100 ~2.0–2.5h / L4 ~4.5h | `bridge_flow_grpo.pt` |
| **GPU 2: Stage `2B-NoKL`** | `--only-stage 2b_nokl --grpo-iters 150 --gan-iters 600` | 同上（`kl_beta=0.0` 对照组，走并行几乎不增墙钟耗时） | A100 ~1.5–2.0h / L4 ~4.0h | `bridge_flow_grpo_nokl.pt` |
| **GPU 3（或接续）: Stage `2C`** | `--only-stage 2c --grpo-iters 150 --gan-iters 600` | `600 iters × 8 步可微展开`（总算力约与原 4×1000 持平，L4 24GB 显存稳跑） | A100 ~1.5h / L4 ~3.0–3.5h | `bridge_flow_arcface_gan.pt` |
| **统一 Eval** | `--only-stage eval --grpo-iters 150 --gan-iters 600` | 全部 5 方法统一评测 + `8-Seed` 热力图 | ~4–6 min | `results/milestone2_flow_3paradigms.json`<br>`figures/m2_flow_3paradigms.png`<br>`figures/m2_seed_variance_grpo_vs_gan.png` |

> **环境初始化命令参考（每台新开 GPU 需执行一次）**：
> 1. 同步代码（排除 `.colab_auth`, `colab_out`, `colab_ops`, `colab_wrap.sh`, `__pycache__`）+ 上传 `colab_out/checkpoints/bridge_flow_s2a.pt`（`2.1G`）；
> 2. 安装依赖：`python3 -m pip install -q lpips diffusers datasets timm gdown einops accelerate scikit-image matplotlib scipy blobfile && python3 -m pip install -q --no-deps facenet-pytorch`；
> 3. 克隆 `https://github.com/openai/guided-diffusion.git` 并复制 `guided_diffusion/` 到 `/content/work/code/guided_diffusion`；
> 4. 下载 `celeba256_250000.pt`（或直接从本地 `colab_out/checkpoints/celeba256_250000.pt` 上传，哪种快用哪种）并跑通 `python3 tests/test_all_modules.py`。

---

## 6. 巡检节奏、异常止损阈值与最终验收标准

### 6.1 强制巡检机制（必须用系统 `schedule` 定时器 + `manage_task list` 校验，禁用 shell `sleep` 等待长任务）

1. **启动后 1 分钟确认（`DurationSeconds: 90`）**：
   - 检查 `nvidia-smi`：GPU 利用率 `>80%`、显存不越界（L4 < `23034 MiB`，A100 < `40960 MiB`）、无 OOM / Traceback，确认已加载 `checkpoints/bridge_flow_s2a.pt`。
2. **修复后 10 分钟参数走势巡检（`DurationSeconds: 600`）**：
   - **不能只看进程活着！必须观察全部关键参数走势**：
     - **`2B-KL`**：检查 `kl_div` 是否处于健康可控范围（预期 **`0.001 – 0.25`**；若 `kl > 0.5` 说明学习率/权重失衡，若持续为 `0.0000` 说明 KL 计算或更新失效）；检查 5 个 reward 分项均值与组内 std 是否均衡（无单一分项独占优势）；检查 `reward_mean` / `reward_max` 是否稳步上升。
     - **`2C`**：检查 `d_loss` 是否在 **`0.5 – 1.8`** 平稳博弈（不得迅速跌到 `0` 或暴涨），`r1`/`r2` 是否温和（`< 1.0`），`aux_loss`（L1+LPIPS+Seam）是否呈现下降趋势，`base_loss` 是否维持在 **`0.03 – 0.06`** 不漂移。
   - **发现苗头不对立刻停训改参重训，绝不硬等训完！**
3. **每小时巡检（`DurationSeconds: 3600`）**：
   - 观察全曲线走势与速度；若某会话接近 Colab 12 小时存活上限且尚未结束，提前 30 分钟备份对应 `*_resume.pt`。

### 6.2 最终验收标准（全部满足才算完成）

1. **文件完整与检验通过**：新版 `bridge_flow_grpo.pt`、`bridge_flow_grpo_nokl.pt`、`bridge_flow_arcface_gan.pt` 全部覆盖保存到 `/home/ithea/projects/ImageRepair/colab_out/checkpoints/` 且全部通过 `zipfile.testzip()` 校验；新版 `milestone2_flow_3paradigms.json`、`m2_flow_3paradigms.png`、`m2_seed_variance_grpo_vs_gan.png` 已同步至 `results/` 与 `figures/`。
2. **必须用多模态 `read_file` 直接看图验收**：
   - 查看新版 `figures/m2_flow_3paradigms.png`：确认 `Flow-GRPO` 偏粉伪影基本消除、五官与肤色自然贴近 GT；`Flow+ArcFace-GAN` 边缘黑黄/紫色高频振铃伪影明显消除、在 20 NFE 下保持清晰轮廓；`Flow-GRPO` 视觉上明显优于 `Flow-GRPO(NoKL)`。
   - 查看新版 `figures/m2_seed_variance_grpo_vs_gan.png`：检查 `Flow+ArcFace-GAN` 是否仍存在明显模式坍塌，并客观记录。
3. **定量指标对比过关**：
   - 在统一 **20 NFE** 评测下，`Flow-GRPO` 全面优于 `Flow-GRPO(NoKL)`（验证 KL 抑制 Reward Hacking），且 `Flow-GRPO` 与 `Flow+ArcFace-GAN` 相对 `BridgeFlow-ODE` 在核心对齐指标（如 `ArcFace` / `LPIPS` / `Seam` / `PSNR`）上应体现清晰、合理且无灾难性画质退化的表现（若同时希望做 M1 vs M2 全 5 掩码公平对比，可另附脚本运行 `bridge_flow_s2a.pt` 与最优模型的 5 掩码测试）。
4. **环境彻底清理**：`colab_wrap.sh sessions` 返回 `No active sessions found on server.`，本地无残留心跳/猎手进程（`ps -ef` 验证）。
5. **报告同步更新**：
   - 运行 `python3 scripts/run_milestone4_report.py` 重建 `results/REPORT_SUMMARY.md`（仅含 M1 与 M2）；
   - 更新 `/home/ithea/projects/ImageRepair/results/FULL_EXPERIMENT_REPORT.md`：移除已弃用的 Milestone 3（MAR）内容，将新版 M2 训练过程、损失配置、统一 20 NFE 定量表、新版对比图及实测结论写入报告。
