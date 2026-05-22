#!/bin/bash

export PYTHONPATH=$PWD

PL_TORCH_DISTRIBUTED_BACKEND=gloo python train/train_vqgan.py \
  dataset=default \
  dataset.root_dir="<INSERT_PATH_TO_NIFTI_FOLDER>" \
  model=vq_gan_3d \
  model.gpus=1 \
  model.default_root_dir_postfix=own_dataset
