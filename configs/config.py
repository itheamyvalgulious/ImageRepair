"""Unified configuration for the 3x3 Orthogonal Image Inpainting Framework.

Covers SJTU 2026 Dec: Repaint (4 Milestones):
  - Milestone 1: Unified data/mask/metric harness + Zero-Shot methods on official DDPM
  - Milestone 2: Bridge Flow fine-tuning + Flow-FK-SMC + Flow-GRPO + Flow-ArcFace-GAN
  - Milestone 3: Latent Mini-MAR from scratch + MAR-FK-SMC + MAR-GRPO + MAR-ArcFace-GAN
  - Milestone 4: Aggregated 3x3 evaluation, figures, and 4-question report artifacts
"""

from dataclasses import dataclass, field
from typing import Dict, List, Tuple


@dataclass
class DataConfig:
    image_size: int = 256
    hf_dataset: str = "korexyz/celeba-hq-256x256"
    train_size: int = 28000
    val_size: int = 1000
    test_size: int = 1000
    eval_subset_size: int = 100  # Fixed subset of unseen test split for high-NFE baselines
    ood_size: int = 20
    split_seed: int = 2026
    # Mask convention strictly enforced everywhere: M=1 known visible, M=0 missing region
    mask_types: Tuple[str, ...] = (
        "center_box",
        "half_face",
        "free_form",
        "semantic_eyes_mouth",
        "noisy_observation",
    )
    noisy_obs_sigmas: Tuple[float, ...] = (0.05, 0.10)


@dataclass
class OfficialDDPMConfig:
    gdrive_file_id: str = "1norNWWGYP3EZ_o05DmoW1ryKuKMmhlCX"
    checkpoint_path: str = "checkpoints/celeba256_250000.pt"
    image_size: int = 256
    num_channels: int = 256
    num_res_blocks: int = 2
    attention_resolutions: Tuple[int, ...] = (32, 16, 8)
    channel_mult: Tuple[int, ...] = (1, 1, 2, 2, 4, 4)
    num_head_channels: int = 64
    learn_sigma: bool = True
    diffusion_steps: int = 1000
    noise_schedule: str = "linear"


@dataclass
class Stage1ZeroShotConfig:
    repaint_steps: int = 250
    repaint_jump_len: int = 10
    repaint_jump_n_sample: int = 10
    pnp_flow_steps: int = 100
    pnp_flow_lr: float = 0.5
    daps_anneal_steps: int = 80
    daps_mcmc_steps: int = 50
    daps_mcmc_lr: float = 1e-4
    daps_obs_sigma: float = 0.01
    fk_smc_particles: Tuple[int, ...] = (1, 2, 4, 8)
    fk_smc_resample_every: int = 8
    fk_smc_temperature: float = 2.0


@dataclass
class Stage2FlowConfig:
    arch_mode: str = "brushnet_dual"  # "brushnet_dual" or "concat_7ch"
    batch_size: int = 16
    lr: float = 1e-4
    epochs: int = 15
    mask_loss_weight: float = 2.0
    euler_steps: int = 20
    # Flow-GRPO
    grpo_group_size: int = 8
    grpo_train_steps: int = 10  # Denoising reduction during RL rollouts
    grpo_sde_eta: float = 0.3
    grpo_clip_eps: float = 0.2
    grpo_kl_beta: float = 0.05
    grpo_lr: float = 5e-6
    grpo_iters: int = 400
    reward_weights: Dict[str, float] = field(
        default_factory=lambda: {"l1": 1.5, "ssim": 1.0, "lpips": 1.5, "arcface": 1.5, "seam": 1.0}
    )
    # ArcFace-GAN (R3GAN-stabilized Feature-Space RpGAN + pixel/perceptual anchor)
    gan_lr_g: float = 1e-5
    gan_lr_d: float = 2e-5
    gan_adv_weight: float = 0.02
    gan_r1_gamma: float = 1.0
    gan_r2_gamma: float = 1.0
    gan_iters: int = 1500
    gan_fast_steps: int = 8


@dataclass
class Stage3MARConfig:
    vae_model_id: str = "stabilityai/sd-vae-ft-ema"
    latent_size: int = 32  # 256 / 8
    latent_channels: int = 4
    patch_size: int = 2  # 16x16 = 256 tokens, each dim = 4*2*2 = 16
    token_dim: int = 16
    embed_dim: int = 512
    depth: int = 12
    num_heads: int = 8
    mlp_head_depth: int = 3
    mlp_head_width: int = 512
    mlp_diff_steps: int = 100
    mlp_sample_steps: int = 20
    mask_ratio_min: float = 0.30
    mask_ratio_max: float = 0.85
    batch_size: int = 64
    lr: float = 3e-4
    epochs: int = 200
    inpaint_rounds: int = 16
    # MAR-GRPO
    grpo_group_size: int = 8
    grpo_clip_eps: float = 0.2
    grpo_kl_beta: float = 0.04
    grpo_lr: float = 2e-5
    grpo_iters: int = 300


@dataclass
class ProjectConfig:
    data: DataConfig = field(default_factory=DataConfig)
    ddpm: OfficialDDPMConfig = field(default_factory=OfficialDDPMConfig)
    stage1: Stage1ZeroShotConfig = field(default_factory=Stage1ZeroShotConfig)
    stage2: Stage2FlowConfig = field(default_factory=Stage2FlowConfig)
    stage3: Stage3MARConfig = field(default_factory=Stage3MARConfig)
    results_dir: str = "results"
    figures_dir: str = "figures"
    checkpoints_dir: str = "checkpoints"
