import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from .acdc import ACDC_Dual_Sequence_Dataset
from .split import get_stratified_split, save_split


def worker_init_fn(worker_id):
    seed = torch.initial_seed() % (2**32)
    np.random.seed(seed)
    random.seed(seed)


def build_dataloaders(cfg):
    data_cfg = cfg["data"]
    loader_cfg = cfg["loader"]
    seed = int(cfg.get("seed", 42))

    train_p, val_p, test_p = get_stratified_split(
        data_cfg["train_root"],
        data_cfg["test_root"],
        seed=seed,
        val_per_group=int(data_cfg.get("val_per_group", 2)),
    )

    split_dir = data_cfg.get("split_output_dir")
    if split_dir:
        save_split(train_p, val_p, test_p, split_dir)

    common = {
        "target_shape": tuple(data_cfg.get("target_shape", [16, 128, 128])),
        "seq_len": int(data_cfg.get("seq_len", 7)),
        "jitter_range": int(data_cfg.get("jitter_range", 1)),
    }

    train_ds = ACDC_Dual_Sequence_Dataset(
        train_p, mode="train", use_jitter=bool(data_cfg.get("train_jitter", True)), **common
    )
    val_ds = ACDC_Dual_Sequence_Dataset(
        val_p, mode="val", use_jitter=False, **common
    )
    test_ds = ACDC_Dual_Sequence_Dataset(
        test_p, mode="test", use_jitter=False, **common
    )

    batch_size = int(loader_cfg.get("batch_size", 1))
    num_workers = int(loader_cfg.get("num_workers", 4))
    pin_memory = bool(loader_cfg.get("pin_memory", True))
    persistent = bool(loader_cfg.get("persistent_workers", True)) and num_workers > 0

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers,
        pin_memory=pin_memory, worker_init_fn=worker_init_fn,
        generator=generator, persistent_workers=persistent,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
        pin_memory=pin_memory, worker_init_fn=worker_init_fn,
        persistent_workers=persistent,
    )
    test_loader = DataLoader(
        test_ds, batch_size=1, shuffle=False, num_workers=num_workers,
        pin_memory=pin_memory, worker_init_fn=worker_init_fn,
        persistent_workers=persistent,
    )
    return train_loader, val_loader, test_loader
