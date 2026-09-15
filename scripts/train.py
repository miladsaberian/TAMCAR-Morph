import argparse
from pathlib import Path

import torch

from tamcar_morph.data.loaders import build_dataloaders
from tamcar_morph.engine import Trainer
from tamcar_morph.losses import RegistrationLoss
from tamcar_morph.models import TAMCARMorph
from tamcar_morph.utils.config import load_config
from tamcar_morph.utils.seed import seed_everything


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    seed_everything(cfg.get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader, _ = build_dataloaders(cfg)
    model = TAMCARMorph(**cfg["model"]).to(device)
    criterion = RegistrationLoss(**cfg["loss"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["training"]["learning_rate"])
    trainer = Trainer(model, criterion, optimizer, device, cfg["output"]["checkpoint_dir"])
    metadata = {"model_size": cfg["model"]["model_size"], "seq_len": cfg["data"]["seq_len"]}
    trainer.fit(train_loader, val_loader, cfg["training"]["epochs"], metadata=metadata)


if __name__ == "__main__":
    main()
