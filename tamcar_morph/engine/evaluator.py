import numpy as np
import torch
from tqdm import tqdm

from tamcar_morph.metrics.registration import compute_dice, compute_folding_rate, compute_std_jacobian


@torch.no_grad()
def evaluate_test_set(model, test_loader, device):
    model.eval()
    rows = []
    for batch in tqdm(test_loader, desc="Test"):
        fixed_seq = batch["fixed_seq"].to(device, non_blocking=True)
        moving_seq = batch["moving_seq"].to(device, non_blocking=True)
        fixed_gt = batch["fixed_gt"].squeeze().cpu().numpy()
        moving_gt = batch["moving_gt"].to(device, non_blocking=True)
        warped_img, flow = model(fixed_seq, moving_seq)
        warped_gt = model.warper(
            moving_gt.float(), flow, mode="nearest", padding_mode="zeros"
        ).round().long().cpu().numpy().squeeze()
        d_rv = compute_dice(fixed_gt == 1, warped_gt == 1)
        d_myo = compute_dice(fixed_gt == 2, warped_gt == 2)
        d_lv = compute_dice(fixed_gt == 3, warped_gt == 3)
        rows.append({
            "Patient": batch["p_id"][0],
            "LV_Dice": d_lv * 100,
            "Myo_Dice": d_myo * 100,
            "RV_Dice": d_rv * 100,
            "Avg_Dice": np.mean([d_lv, d_myo, d_rv]) * 100,
            "Whole_Dice": compute_dice(fixed_gt > 0, warped_gt > 0) * 100,
            "Folding_Rate": compute_folding_rate(flow),
            "Std_Jac": compute_std_jacobian(flow),
        })
    return rows
