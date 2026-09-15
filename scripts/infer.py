import argparse
from pathlib import Path

import numpy as np
import torch

from tamcar_morph.data.acdc import ACDC_Dual_Sequence_Dataset
from tamcar_morph.models import TAMCARMorph
from tamcar_morph.utils.checkpoint import load_checkpoint
from tamcar_morph.utils.config import load_config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--patient-dir", required=True)
    parser.add_argument("--output-dir", default="outputs/inference")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TAMCARMorph(**cfg["model"]).to(device)
    load_checkpoint(args.checkpoint, model, map_location=device)
    model.eval()

    ds = ACDC_Dual_Sequence_Dataset(
        [args.patient_dir],
        target_shape=tuple(cfg["data"].get("target_shape", [16, 128, 128])),
        seq_len=int(cfg["data"].get("seq_len", 7)),
        mode="test",
        use_jitter=False,
        jitter_range=0,
    )
    sample = ds[0]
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
