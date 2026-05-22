from dataset import DEFAULTDataset, DEFAULTPairedDataset
from dataset.default import split_sequence_deterministically


def get_dataset(cfg):
    if cfg.dataset.name == 'DEFAULT':
        use_paired = getattr(cfg.dataset, 'use_paired', False)
        enable_split = getattr(cfg.dataset, 'enable_split', False)
        val_fraction = getattr(cfg.dataset, 'val_fraction', 0.1)
        split_seed = getattr(cfg.dataset, 'split_seed', 42)
        if use_paired:
            target_subdir = getattr(cfg.dataset, 'target_subdir', 'target')
            condition_subdir = getattr(cfg.dataset, 'condition_subdir', 'corrupted')
            base_dataset = DEFAULTPairedDataset(
                root_dir=cfg.dataset.root_dir,
                target_subdir=target_subdir,
                condition_subdir=condition_subdir,
                augment=False)
            if enable_split:
                train_file_names, val_file_names = split_sequence_deterministically(
                    base_dataset.file_names,
                    val_fraction=val_fraction,
                    seed=split_seed)
                train_dataset = DEFAULTPairedDataset(
                    root_dir=cfg.dataset.root_dir,
                    target_subdir=target_subdir,
                    condition_subdir=condition_subdir,
                    augment=True,
                    file_names=train_file_names)
                val_dataset = DEFAULTPairedDataset(
                    root_dir=cfg.dataset.root_dir,
                    target_subdir=target_subdir,
                    condition_subdir=condition_subdir,
                    augment=False,
                    file_names=val_file_names)
            else:
                train_dataset = DEFAULTPairedDataset(
                    root_dir=cfg.dataset.root_dir,
                    target_subdir=target_subdir,
                    condition_subdir=condition_subdir,
                    augment=True)
                val_dataset = DEFAULTPairedDataset(
                    root_dir=cfg.dataset.root_dir,
                    target_subdir=target_subdir,
                    condition_subdir=condition_subdir,
                    augment=False)
        else:
            base_dataset = DEFAULTDataset(
                root_dir=cfg.dataset.root_dir,
                augment=False)
            if enable_split:
                train_file_paths, val_file_paths = split_sequence_deterministically(
                    base_dataset.file_paths,
                    val_fraction=val_fraction,
                    seed=split_seed)
                train_dataset = DEFAULTDataset(
                    root_dir=cfg.dataset.root_dir,
                    augment=True,
                    file_paths=train_file_paths)
                val_dataset = DEFAULTDataset(
                    root_dir=cfg.dataset.root_dir,
                    augment=False,
                    file_paths=val_file_paths)
            else:
                train_dataset = DEFAULTDataset(
                    root_dir=cfg.dataset.root_dir,
                    augment=True)
                val_dataset = DEFAULTDataset(
                    root_dir=cfg.dataset.root_dir,
                    augment=False)
        sampler = None
        return train_dataset, val_dataset, sampler
    raise ValueError("Only the DEFAULT dataset is available in this repository")
