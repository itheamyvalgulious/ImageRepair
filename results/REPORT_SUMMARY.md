# Milestone 4: Benchmark Summary — Stage 1 (Official DDPM) & Stage 2 (Flow Matching)

> Note: Milestone 3 (Mini-MAR) has been officially deprecated and is excluded from this report.

### Stage 1 Zero-Shot (Official DDPM) — center_box

| Method | PSNR (↑) | SSIM (↑) | LPIPS (↓) | ArcFace (↑) | Seam (↓) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Naive | 13.71 | 0.7320 | 0.5385 | 0.2209 | 0.4264 |
| RePaint | 18.17 | 0.7580 | 0.4203 | 0.3244 | 0.1511 |
| PnP-Flow(DDPM) | 23.33 | 0.8811 | 0.0982 | 0.3703 | 0.0558 |
| DAPS | 24.18 | 0.8364 | 0.1176 | 0.4292 | 0.0471 |
| DAPS+FK-SMC(K=4) | 24.42 | 0.8389 | 0.1179 | 0.5393 | 0.0469 |

### Stage 1 Zero-Shot (Official DDPM) — half_face

| Method | PSNR (↑) | SSIM (↑) | LPIPS (↓) | ArcFace (↑) | Seam (↓) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Naive | 10.07 | 0.4997 | 0.7882 | 0.6194 | 0.4355 |
| RePaint | 13.42 | 0.5346 | 0.6580 | 0.6844 | 0.1268 |
| PnP-Flow(DDPM) | 15.12 | 0.7155 | 0.2643 | 0.6867 | 0.0568 |
| DAPS | 16.50 | 0.6966 | 0.2614 | 0.7241 | 0.0489 |
| DAPS+FK-SMC(K=4) | 17.31 | 0.7033 | 0.2531 | 0.7864 | 0.0491 |

### Stage 1 Zero-Shot (Official DDPM) — free_form

| Method | PSNR (↑) | SSIM (↑) | LPIPS (↓) | ArcFace (↑) | Seam (↓) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Naive | 10.46 | 0.4511 | 0.9245 | 0.2073 | 0.4558 |
| RePaint | 15.91 | 0.5493 | 0.6068 | 0.4583 | 0.1281 |
| PnP-Flow(DDPM) | 20.83 | 0.7774 | 0.1974 | 0.5475 | 0.0498 |
| DAPS | 22.40 | 0.7624 | 0.1884 | 0.5927 | 0.0394 |
| DAPS+FK-SMC(K=4) | 22.48 | 0.7669 | 0.1850 | 0.6873 | 0.0393 |

### Stage 1 Zero-Shot (Official DDPM) — semantic_eyes_mouth

| Method | PSNR (↑) | SSIM (↑) | LPIPS (↓) | ArcFace (↑) | Seam (↓) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Naive | 17.00 | 0.8666 | 0.2856 | 0.7067 | 0.4123 |
| RePaint | 22.26 | 0.8893 | 0.1886 | 0.7192 | 0.1185 |
| PnP-Flow(DDPM) | 28.03 | 0.9465 | 0.0419 | 0.7412 | 0.0494 |
| DAPS | 27.77 | 0.8838 | 0.0816 | 0.7656 | 0.0408 |
| DAPS+FK-SMC(K=4) | 27.97 | 0.8846 | 0.0806 | 0.8192 | 0.0411 |

### Stage 1 Zero-Shot (Official DDPM) — noisy_observation

| Method | PSNR (↑) | SSIM (↑) | LPIPS (↓) | ArcFace (↑) | Seam (↓) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Naive | 13.53 | 0.4334 | 0.6518 | 0.2268 | 0.4604 |
| RePaint | 18.35 | 0.4608 | 0.4973 | 0.3046 | 0.1688 |
| PnP-Flow(DDPM) | 21.90 | 0.7475 | 0.1612 | 0.3433 | 0.0603 |
| DAPS | 21.78 | 0.6532 | 0.3367 | 0.3799 | 0.0269 |
| DAPS+FK-SMC(K=4) | 21.89 | 0.6546 | 0.3323 | 0.4828 | 0.0264 |

### Stage 2 Flow Matching Backbone (Bridge Flow / FK-SMC / GRPO / ArcFace-GAN, unified 20 NFE)

| Method | PSNR (↑) | SSIM (↑) | LPIPS (↓) | ArcFace (↑) | Seam (↓) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| BridgeFlow-ODE | 15.64 | 0.7068 | 0.1994 | 0.6897 | 0.0711 |
| Flow+FK-SMC(K=4) | 16.11 | 0.6496 | 0.2391 | 0.7728 | 0.0857 |
| Flow-GRPO | 15.83 | 0.7067 | 0.1945 | 0.7455 | 0.0707 |
| Flow-GRPO(NoKL) | 16.14 | 0.7046 | 0.2018 | 0.7023 | 0.0718 |
| Flow+ArcFace-GAN | 17.66 | 0.7291 | 0.1555 | 0.7871 | 0.0595 |
