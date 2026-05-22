from torch.utils.data import Dataset
import torchio as tio
import os
import random
from typing import List, Optional, Sequence, Tuple
import argparse


PREPROCESSING_TRANSORMS = tio.Compose([
    tio.RescaleIntensity(out_min_max=(-1, 1)),
    tio.CropOrPad(target_shape=(160, 160, 64))
])

TRAIN_TRANSFORMS = tio.Compose([
    tio.RandomFlip(axes=(1), flip_probability=0.5),
])


def split_sequence_deterministically(
    items: Sequence[str],
    val_fraction: float = 0.1,
    seed: int = 42,
) -> Tuple[List[str], List[str]]:
    if not 0 <= val_fraction < 1:
        raise ValueError(f"val_fraction must be in [0, 1), got {val_fraction}")

    items = list(items)
    if len(items) <= 1 or val_fraction == 0:
        return items, []

    indices = list(range(len(items)))
    random.Random(seed).shuffle(indices)

    val_count = int(round(len(items) * val_fraction))
    val_count = max(1, min(len(items) - 1, val_count))

    val_indices = set(indices[:val_count])
    train_items = [items[idx] for idx in range(len(items)) if idx not in val_indices]
    val_items = [items[idx] for idx in range(len(items)) if idx in val_indices]
    return train_items, val_items


class DEFAULTDataset(Dataset):
    def __init__(
        self,
        root_dir: str,
        split: Optional[str] = None,
        augment: bool = True,
        file_paths: Optional[Sequence[str]] = None,
    ):
        super().__init__()
        self.root_dir = os.path.join(root_dir, split) if split else root_dir
        self.preprocessing = PREPROCESSING_TRANSORMS
        self.transforms = TRAIN_TRANSFORMS if augment else None
        self.file_paths = list(file_paths) if file_paths is not None else self.get_data_files()

    def get_data_files(self):
        nifti_file_names = os.listdir(self.root_dir)
        file_paths = [
            os.path.join(self.root_dir, nifti_file_name)
            for nifti_file_name in nifti_file_names
            if nifti_file_name.lower().endswith(('.nii', '.nii.gz'))
        ]
        return sorted(file_paths)

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx: int):
        img = tio.ScalarImage(self.file_paths[idx])
        img = self.preprocessing(img)
        if self.transforms is not None:
            img = self.transforms(img)
        return {'data': img.data.permute(0, -1, 1, 2)}


class DEFAULTPairedDataset(Dataset):
    def __init__(
        self,
        root_dir: str,
        split: Optional[str] = None,
        target_subdir: str = "target",
        condition_subdir: str = "corrupted",
        augment: bool = True,
        file_names: Optional[Sequence[str]] = None,
    ):
        super().__init__()
        self.root_dir = os.path.join(root_dir, split) if split else root_dir
        self.target_dir = os.path.join(self.root_dir, target_subdir)
        self.condition_dir = os.path.join(self.root_dir, condition_subdir)

        if not os.path.isdir(self.target_dir):
            raise FileNotFoundError(f"Target directory not found: {self.target_dir}")
        if not os.path.isdir(self.condition_dir):
            raise FileNotFoundError(f"Condition directory not found: {self.condition_dir}")

        self.preprocessing = PREPROCESSING_TRANSORMS
        self.transforms = TRAIN_TRANSFORMS if augment else None
        self.file_names = list(file_names) if file_names is not None else self.get_common_file_names()

    def get_common_file_names(self):
        target_files = {f for f in os.listdir(self.target_dir) if f.lower().endswith((".nii", ".nii.gz"))}
        condition_files = {f for f in os.listdir(self.condition_dir) if f.lower().endswith((".nii", ".nii.gz"))}
        common = sorted(target_files & condition_files)
        if not common:
            raise RuntimeError(f"No matching NIfTI files found between {self.target_dir} and {self.condition_dir}")
        return common

    def __len__(self):
        return len(self.file_names)

    def __getitem__(self, idx: int):
        file_name = self.file_names[idx]
        target_img = tio.ScalarImage(os.path.join(self.target_dir, file_name))
        cond_img = tio.ScalarImage(os.path.join(self.condition_dir, file_name))

        subject = tio.Subject(target=target_img, condition=cond_img)
        subject = self.preprocessing(subject)
        if self.transforms is not None:
            subject = self.transforms(subject)

        target = subject.target.data.permute(0, -1, 1, 2)
        condition = subject.condition.data.permute(0, -1, 1, 2)
        return {'data': target, 'cond': condition}
