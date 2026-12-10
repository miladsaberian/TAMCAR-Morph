import argparse
from pathlib import Path

import numpy as np
import torch

from tamcar_morph.data.acdc import ACDC_Dual_Sequence_Dataset
from tamcar_morph.data.mnms import MnM_Dual_Sequence_Loader
from tamcar_morph.models import TAMCARMorph
from tamcar_morph.utils.checkpoint import load_checkpoint
from tamcar_morph.utils.config import load_config


def _build_mnms_dataset(data_cfg):
    return MnM_Dual_Sequence_Loader(
        root_dir=data_cfg["mnms_root"],
        metadata_csv=data_cfg.get("mnms_metadata_csv"),
        split=data_cfg.get("mnms_test_split", "test"),
        target_shape=tuple(data_cfg.get("target_shape", [16, 128, 128])),
        seq_len=int(data_cfg.get("seq_len", 7)),
        mode="test",
        use_jitter=False,
        jitter_range=0,
        preprocess_mode=data_cfg.get("mnms_preprocess_mode", "xy_align"),
        crop_mode=data_cfg.get("mnms_crop_mode", "center"),
        normalization=data_cfg.get("mnms_normalization", "minmax"),
        target_xy_spacing=tuple(
            data_cfg.get("mnms_target_xy_spacing", [1.4843800067901611, 1.4843800067901611])
        ),
        target_z_spacing=float(data_cfg.get("mnms_target_z_spacing", 10.0)),
        strict_affine=bool(data_cfg.get("mnms_strict_affine", True)),
        verbose=bool(data_cfg.get("mnms_verbose", True)),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--patient-dir",
        help="ACDC patient directory; required when data.dataset=ACDC.",
    )
    parser.add_argument(
        "--patient-id",
        help="M&Ms patient ID; defaults to the first patient in the configured test split.",
    )
    parser.add_argument("--output-dir", default="outputs/inference")
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_cfg = cfg["data"]
    dataset_type = str(data_cfg.get("dataset", "ACDC")).strip().lower()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TAMCARMorph(**cfg["model"]).to(device)
    load_checkpoint(args.checkpoint, model, map_location=device)
    model.eval()

    if dataset_type == "acdc":
        if not args.patient_dir:
            parser.error("--patient-dir is required when data.dataset=ACDC")
        ds = ACDC_Dual_Sequence_Dataset(
            [args.patient_dir],
            target_shape=tuple(data_cfg.get("target_shape", [16, 128, 128])),
            seq_len=int(data_cfg.get("seq_len", 7)),
            mode="test",
            use_jitter=False,
            jitter_range=0,
            assume_mm=bool(data_cfg.get("acdc_assume_mm", False)),
        )
        sample = ds[0]
    elif dataset_type in {"mnms", "m&ms", "m&m", "mnm"}:
        if not data_cfg.get("mnms_root"):
            parser.error("data.mnms_root must be set when data.dataset=M&Ms")
        ds = _build_mnms_dataset(data_cfg)
        if args.patient_id:
            requested_id = str(args.patient_id).strip().upper()
            matching_indices = [
                i for i, record in enumerate(ds.patient_records)
                if str(record["pid"]).upper() == requested_id
            ]
            if not matching_indices:
                parser.error(
                    f"Patient ID {args.patient_id!r} is not present in the configured M&Ms test split."
                )
            sample = ds[matching_indices[0]]
        else:
            sample = ds[0]
    else:
        parser.error("data.dataset must be ACDC or M&Ms")

    with torch.no_grad():
        warped, flow = model(
            sample["fixed_seq"].unsqueeze(0).to(device),
            sample["moving_seq"].unsqueeze(0).to(device),
        )
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / f"{sample['p_id']}_warped.npy", warped.squeeze().cpu().numpy())
    np.save(out / f"{sample['p_id']}_flow.npy", flow.squeeze().cpu().numpy())
    print(f"Saved inference outputs to {out}")


if __name__ == "__main__":
    main()
