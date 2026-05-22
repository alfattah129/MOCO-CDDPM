# MoCo-cDDPM

MoCo-cDDPM is a latent conditional denoising diffusion probabilistic framework for retrospective motion artifact correction in 3D brain MRI.

The framework uses a three-stage workflow:

1. Train a 3D VQGAN to compress MRI volumes into a latent representation.
2. Pretrain a DDPM on motion-free MRI volumes.
3. Train a conditional DDPM using paired motion-corrupted and motion-free MRI volumes.

The goal is to reconstruct motion-free 3D MRI volumes from motion-corrupted inputs while preserving anatomical structure.

## Model Architecture

![MoCo-cDDPM model architecture](assets/Model%20Architecture.jpg)


## Repository Layout

```text
config/
  base_cfg.yaml
  dataset/default.yaml
  model/ddpm.yaml
  model/vq_gan_3d.yaml

dataset/
  default.py

train/
  train_vqgan.py
  train_ddpm.py
  get_dataset.py

ddpm/
  diffusion.py
  unet.py

vq_gan_3d/
  model/vqgan.py
  model/codebook.py
  model/lpips.py

tools/
  sample_once.py

notebooks/
  cddpm_sampling.ipynb

comparison models/
  highresnet/
  highresnet.ipynb
  swineunetr.ipynb
  unet3d.ipynb
  dynunet.ipynb
```

## Setup

Install the required packages:

```bash
pip install -r requirements.txt
```

On Windows, run commands from the repository root and set:

```bat
set PYTHONPATH=%cd%
```

## Data Format

For VQGAN training or DDPM pretraining, place motion-free NIfTI files in one folder:

```text
root_dir/
  sub_000001.nii
  sub_000002.nii
  sub_000003.nii
```

For conditional DDPM training, use paired folders with matching filenames:

```text
root_dir/
  target/
    sub_000001.nii
    sub_000002.nii
  corrupted/
    sub_000001.nii
    sub_000002.nii
```

The preprocessing pipeline rescales intensities to `[-1, 1]` and crops/pads volumes to `(160, 160, 64)`.

## Training

### 1. Train VQGAN

```bat
set PYTHONPATH=%cd% && set PL_TORCH_DISTRIBUTED_BACKEND=gloo && python train\train_vqgan.py dataset=default dataset.root_dir="D:\cuda\Dataset\VQGAN_training" model=vq_gan_3d model.gpus=1 model.default_root_dir="D:/cuda/MOCO-CDDPM/checkpoints/VQGAN_Final" model.default_root_dir_postfix=own_dataset model.precision=16 model.downsample=[4,4,4] model.embedding_dim=8 model.n_hiddens=16 model.num_groups=4 model.batch_size=1 model.num_workers=2 model.n_codes=16384 model.gradient_clip_val=1.0 model.lr=3e-4 model.discriminator_iter_start=10000 model.perceptual_weight=4 model.image_gan_weight=1 model.video_gan_weight=1 model.gan_feat_weight=4 model.accumulate_grad_batches=2 model.max_epochs=50
```

### 2. Pretrain DDPM

```bat
set PYTHONPATH=%cd% && python train\train_ddpm.py model=ddpm dataset=default dataset.use_paired=false model.denoising_fn=Unet3D model.vqgan_ckpt="D:/cuda/MOCO-CDDPM/checkpoints/VQGAN_Final/DEFAULT/own_dataset/lightning_logs/version_0/checkpoints/latest_checkpoint.ckpt" model.diffusion_img_size=40 model.diffusion_depth_size=16 model.diffusion_num_channels=8 model.dim_mults=[1,2,4,8] model.batch_size=8 model.num_workers=2 model.gradient_accumulate_every=1 model.train_lr=1e-4 model.ema_decay=0.995 model.save_and_sample_every=1000 model.gpus=0 model.amp=True model.results_folder="D:/cuda/MOCO-CDDPM/checkpoints/ddpm_final" model.results_folder_postfix=full_dataset_pretraining_500
```

Resume from a saved milestone:

```bat
model.load_milestone="D:\cuda\MOCO-CDDPM\checkpoints\ddpm_final\DEFAULT\full_dataset_pretraining_500\model-259.pt"
```

### 3. Train Conditional DDPM

```bat
set PYTHONPATH=%cd% && python train\train_ddpm.py model=ddpm dataset=default dataset.use_paired=true dataset.target_subdir=target dataset.condition_subdir=corrupted model.denoising_fn=Unet3D model.vqgan_ckpt="D:/cuda/MOCO-CDDPM/checkpoints/vq_gan/DEFAULT/own_dataset/lightning_logs/version_0/checkpoints/latest_checkpoint.ckpt" model.diffusion_img_size=40 model.diffusion_depth_size=16 model.diffusion_num_channels=8 model.dim_mults=[1,2,4,8] model.batch_size=4 model.num_workers=2 model.gradient_accumulate_every=1 model.train_lr=1e-4 model.ema_decay=0.995 model.save_and_sample_every=1000 model.gpus=0 model.amp=True +model.fixed_sampling_seed=1 model.results_folder="D:/cuda/MOCO-CDDPM/checkpoints/ddpm_final" model.results_folder_postfix=CDDPM_full_dataset_500 model.load_milestone="D:\cuda\MOCO-CDDPM\checkpoints\ddpm_final\DEFAULT\CDDPM_full_dataset_500\model-555.pt"
```

## Sampling

Use the notebook for most inference work:

```text
notebooks/cddpm_sampling.ipynb
```

It supports:

- paired dataset inference,
- unpaired folder inference,
- single-file inference,
- SSIM and PSNR metric logging,
- GIF and NIfTI output saving.


## Supervised Comparison Models

The `comparison models/` folder contains notebooks for supervised baselines:

- HighResNet
- SwinUNETR
- UNet3D
- DynUNet

Each notebook uses the same preprocessing and patchwise training setup for comparison with MoCo-cDDPM outputs.

## Acknowledgement

This codebase is built heavily on the Medical Diffusion repository and paper: **Medical Diffusion: Denoising Diffusion Probabilistic Models for 3D Medical Image Synthesis**.

Original paper: https://arxiv.org/abs/2211.03364

