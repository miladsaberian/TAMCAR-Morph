import random
import glob
import os
import nibabel as nib
import numpy as np
import torch
from torch.utils.data import DataLoader
from .acdc import ACDC_Dual_Sequence_Dataset
from .mnms import MnM_Dual_Sequence_Loader
from .split import get_stratified_split, save_split


def worker_init_fn(worker_id):
    seed = torch.initial_seed() % (2**32)
    np.random.seed(seed)
    random.seed(seed)

class _ACDCSpacingDataset(torch.utils.data.Dataset):
    """Add physical voxel spacing without modifying the original ACDC dataset."""

    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        sample = self.dataset[idx]

        patient_dir = self.dataset.patient_list[idx]
        cine_files = sorted(
            glob.glob(os.path.join(os.fspath(patient_dir), "*4d.nii*"))
        )

        if not cine_files:
            raise FileNotFoundError(
                f"No 4D cine volume found in {patient_dir}"
            )

        image = nib.load(cine_files[0])

        sx, sy, sz = image.header.get_zooms()[:3]

        spatial_unit = image.header.get_xyzt_units()[0]
        unit_scale = {
            "mm": 1.0,
            "meter": 1000.0,
            "micron": 0.001,
        }.get(spatial_unit, 1.0)

        spacing_dhw = (
            float(sz) * unit_scale,
            float(sx) * unit_scale,
            float(sy) * unit_scale,
        )

        sample["voxel_spacing_dhw"] = torch.tensor(
            spacing_dhw,
            dtype=torch.float32,
        )

        return sample

def _make_loader(dataset, batch_size, shuffle, loader_cfg, seed):
    num_workers = int(loader_cfg.get("num_workers", 4))
    pin_memory = bool(loader_cfg.get("pin_memory", True))
    persistent = bool(loader_cfg.get("persistent_workers", True)) and num_workers > 0
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=worker_init_fn,
        generator=generator,
        persistent_workers=persistent,
    )


def build_dataloaders(cfg):
    """Build ACDC or M&Ms loaders using ``data.dataset`` in the config."""
    data_cfg = cfg["data"]
    loader_cfg = cfg["loader"]
    seed = int(cfg.get("seed", 42))
    dataset_type = str(data_cfg.get("dataset", "ACDC")).strip().lower()

    common = {
        "target_shape": tuple(data_cfg.get("target_shape", [16, 128, 128])),
        "seq_len": int(data_cfg.get("seq_len", 7)),
        "jitter_range": int(data_cfg.get("jitter_range", 1)),
    }

    if dataset_type == "acdc":
        train_p, val_p, test_p = get_stratified_split(
            data_cfg["train_root"],
            data_cfg["test_root"],
            seed=seed,
            val_per_group=int(data_cfg.get("val_per_group", 2)),
        )
        split_dir = data_cfg.get("split_output_dir")
        if split_dir:
            save_split(train_p, val_p, test_p, split_dir)


        train_ds = ACDC_Dual_Sequence_Dataset(
            train_p,
            mode="train",
            use_jitter=bool(data_cfg.get("train_jitter", True)),
            **common,
        )
        val_ds = ACDC_Dual_Sequence_Dataset(
            val_p, mode="val", use_jitter=False, **common,
        )
        test_ds = ACDC_Dual_Sequence_Dataset(
            test_p, mode="test", use_jitter=False, **common,
        )
        test_ds = _ACDCSpacingDataset(test_ds)

    elif dataset_type in {"mnms", "m&ms", "m&m", "mnm"}:
        mnms_root = data_cfg.get("mnms_root")
        if not mnms_root:
            raise ValueError(
                "data.mnms_root must point to the M&Ms root directory "
                "(the folder containing Training/, Validation/ and Testing/)."
            )
        mnms_options = {
            "root_dir": mnms_root,
            "metadata_csv": data_cfg.get("mnms_metadata_csv"),
            "preprocess_mode": data_cfg.get("mnms_preprocess_mode", "xy_align"),
            "crop_mode": data_cfg.get("mnms_crop_mode", "center"),
            "normalization": data_cfg.get("mnms_normalization", "minmax"),
            "target_xy_spacing": tuple(
                data_cfg.get("mnms_target_xy_spacing", [1.4843800067901611, 1.4843800067901611])
            ),
            "target_z_spacing": float(data_cfg.get("mnms_target_z_spacing", 10.0)),
            "strict_affine": bool(data_cfg.get("mnms_strict_affine", True)),
            "verbose": bool(data_cfg.get("mnms_verbose", True)),
            **common,
        }
        train_ds = MnM_Dual_Sequence_Loader(
            split=data_cfg.get("mnms_train_split", "train_labeled"),
            mode="train",
            use_jitter=bool(data_cfg.get("train_jitter", True)),
            **mnms_options,
        )
        val_ds = MnM_Dual_Sequence_Loader(
            split=data_cfg.get("mnms_val_split", "validation"),
            mode="val",
            use_jitter=False,
            **mnms_options,
        )
        test_ds = MnM_Dual_Sequence_Loader(
            split=data_cfg.get("mnms_test_split", "test"),
            mode="test",
            use_jitter=False,
            **mnms_options,
        )
    else:
        raise ValueError(
            f"Unsupported data.dataset={data_cfg.get('dataset')!r}. "
            "Choose 'ACDC' or 'M&Ms'."
        )

    batch_size = int(loader_cfg.get("batch_size", 1))
    train_loader = _make_loader(train_ds, batch_size, True, loader_cfg, seed)
    val_loader = _make_loader(val_ds, batch_size, False, loader_cfg, seed)
    # Keep one patient per batch: evaluation reports patient-specific spacing.
    test_loader = _make_loader(test_ds, 1, False, loader_cfg, seed)
    return train_loader, val_loader, test_loader
