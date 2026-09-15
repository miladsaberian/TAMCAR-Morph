import time

import torch
from tqdm import tqdm

from tamcar_morph.metrics.registration import hard_dice_per_class
from tamcar_morph.utils.checkpoint import save_checkpoint
from tamcar_morph.utils.meters import AverageMeter


class Trainer:
    def __init__(self, model, criterion, optimizer, device, output_dir):
        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
        self.device = device
        self.output_dir = output_dir
        self.best_loss = float("inf")
        self.best_dice = -float("inf")

    def train_one_epoch(self, loader, epoch):
        self.model.train()
        loss_meter = AverageMeter()
        sim_meter = AverageMeter()
        reg_meter = AverageMeter()
        for batch in tqdm(loader, desc=f"Epoch {epoch}", leave=False):
            fixed_seq = batch["fixed_seq"].to(self.device, non_blocking=True)
            moving_seq = batch["moving_seq"].to(self.device, non_blocking=True)
            fixed = fixed_seq[:, fixed_seq.shape[1] // 2].contiguous()
            self.optimizer.zero_grad(set_to_none=True)
            warped, flow = self.model(fixed_seq, moving_seq)
            loss, sim, reg = self.criterion(fixed, warped, flow)
            loss.backward()
            self.optimizer.step()
            bs = fixed_seq.size(0)
            loss_meter.update(loss.item(), bs)
            sim_meter.update(sim.item(), bs)
            reg_meter.update(reg.item(), bs)
        return {"loss": loss_meter.avg, "sim": sim_meter.avg, "reg": reg_meter.avg}

    @torch.no_grad()
    def validate(self, loader):
        self.model.eval()
        loss_meter = AverageMeter()
        sim_meter = AverageMeter()
        reg_meter = AverageMeter()
        dice_meter = AverageMeter()
        for batch in tqdm(loader, desc="Validation", leave=False):
            fixed_seq = batch["fixed_seq"].to(self.device, non_blocking=True)
            moving_seq = batch["moving_seq"].to(self.device, non_blocking=True)
            fixed_gt = batch["fixed_gt"].to(self.device, non_blocking=True)
            moving_gt = batch["moving_gt"].to(self.device, non_blocking=True)
            fixed = fixed_seq[:, fixed_seq.shape[1] // 2].contiguous()
            warped, flow = self.model(fixed_seq, moving_seq)
            loss, sim, reg = self.criterion(fixed, warped, flow)
            warped_gt = self.model.warper(moving_gt.float(), flow, mode="nearest", padding_mode="zeros").round().long()
            dice = hard_dice_per_class(warped_gt, fixed_gt, num_classes=4).mean().item()
            bs = fixed_seq.size(0)
            loss_meter.update(loss.item(), bs)
            sim_meter.update(sim.item(), bs)
            reg_meter.update(reg.item(), bs)
            dice_meter.update(dice, bs)
        return {"loss": loss_meter.avg, "sim": sim_meter.avg, "reg": reg_meter.avg, "dice": dice_meter.avg}

    def fit(self, train_loader, val_loader, num_epochs, metadata=None):
        history = {"train_loss": [], "val_loss": [], "val_dice": []}
        for epoch in range(1, num_epochs + 1):
            start = time.time()
            train_stats = self.train_one_epoch(train_loader, epoch)
            val_stats = self.validate(val_loader)
            history["train_loss"].append(train_stats["loss"])
            history["val_loss"].append(val_stats["loss"])
            history["val_dice"].append(val_stats["dice"])
            base = dict(
                train_loss=train_stats["loss"],
                train_sim=train_stats["sim"],
                train_reg=train_stats["reg"],
                val_loss=val_stats["loss"],
                val_sim=val_stats["sim"],
                val_reg=val_stats["reg"],
                val_dice=val_stats["dice"],
                history=history,
                **(metadata or {}),
            )
            if val_stats["loss"] < self.best_loss:
                self.best_loss = val_stats["loss"]
                save_checkpoint(f"{self.output_dir}/best_loss.pt", self.model, self.optimizer, epoch, best_loss=self.best_loss, best_dice=self.best_dice, **base)
                print(
                    f"    Best LOSS Model Saved! | Val Loss: {val_stats['loss']:.4f} | "
                    f"Val Dice: {val_stats['dice']:.4f}"
                )
            if val_stats["dice"] > self.best_dice:
                self.best_dice = val_stats["dice"]
                save_checkpoint(f"{self.output_dir}/best_dice.pt", self.model, self.optimizer, epoch, best_loss=self.best_loss, best_dice=self.best_dice, **base)
                print(
                    f"    Best DICE Model Saved! | Val Dice: {val_stats['dice']:.4f} | "
                    f"Val Loss: {val_stats['loss']:.4f}"
                )
            save_checkpoint(f"{self.output_dir}/last.pt", self.model, self.optimizer, epoch, best_loss=self.best_loss, best_dice=self.best_dice, **base)
            elapsed = time.time() - start
            current_lr = self.optimizer.param_groups[0]["lr"]
            print(
                f"Epoch {epoch}/{num_epochs} | ⏳ {elapsed:.1f}s | LR: {current_lr:.7f} | "
                f"Train Loss: {train_stats['loss']:.4f} | Train Sim: {train_stats['sim']:.4f} | "
                f"Train Reg: {train_stats['reg']:.6f} | Val Loss: {val_stats['loss']:.4f} | "
                f"Val Dice: {val_stats['dice']:.4f}"
            )
        return history
