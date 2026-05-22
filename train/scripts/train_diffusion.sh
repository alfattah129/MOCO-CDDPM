#!/bin/bash

export PYTHONPATH=$PWD

python train/train_ddpm.py \
  model=ddpm \
  dataset=default \
  dataset.root_dir="<INSERT_PATH_TO_DEFAULT_DATASET>" \
  dataset.use_paired=true \
  dataset.target_subdir=target \
  dataset.condition_subdir=corrupted \
  model.denoising_fn=Unet3D \
  model.vqgan_ckpt="<INSERT_PATH_TO_VQGAN_CHECKPOINT>" \
  model.diffusion_img_size=40 \
  model.diffusion_depth_size=16 \
  model.diffusion_num_channels=8 \
  model.dim_mults=[1,2,4,8]
