import argparse
from pathlib import Path

import pandas as pd
import torch

from tamcar_morph.data.loaders import build_dataloaders
from tamcar_morph.engine import evaluate_test_set
from tamcar_morph.models import TAMCARMorph
from tamcar_morph.utils.checkpoint import load_checkpoint
from tamcar_morph.utils.config import load_config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default="outputs/reports/tamcar_report.csv")
    args = parser.parse_args()
    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, _, test_loader = build_dataloaders(cfg)
    model = TAMCARMorph(**cfg["model"]).to(device)
    load_checkpoint(args.checkpoint, model, map_location=device)
    rows = evaluate_test_set(model, test_loader, device)
    df = pd.DataFrame(rows)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    print(df.describe(include="all"))


if __name__ == "__main__":
    main()
