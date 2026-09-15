import numpy as np
import torch
import torch.nn.functional as F


def compute_dice(gt, pred):
    intersection = np.sum(gt * pred)
    union = np.sum(gt) + np.sum(pred)
    return (2.0 * intersection) / (union + 1e-8)


def jacobian_determinant(flow):
    if flow.ndim == 4:
        flow = flow.unsqueeze(0)
    if flow.ndim != 5 or flow.shape[1] != 3:
        raise ValueError("flow must have shape [B,3,D,H,W].")
    dx = F.pad(flow[:, :, :, :, 1:] - flow[:, :, :, :, :-1], (0, 1, 0, 0, 0, 0), mode="replicate")
    dy = F.pad(flow[:, :, :, 1:, :] - flow[:, :, :, :-1, :], (0, 0, 0, 1, 0, 0), mode="replicate")
    dz = F.pad(flow[:, :, 1:, :, :] - flow[:, :, :-1, :, :], (0, 0, 0, 0, 0, 1), mode="replicate")
    dux_dx, dux_dy, dux_dz = dx[:, 0], dy[:, 0], dz[:, 0]
    duy_dx, duy_dy, duy_dz = dx[:, 1], dy[:, 1], dz[:, 1]
    duz_dx, duz_dy, duz_dz = dx[:, 2], dy[:, 2], dz[:, 2]
    J00, J01, J02 = 1 + dux_dx, dux_dy, dux_dz
    J10, J11, J12 = duy_dx, 1 + duy_dy, duy_dz
    J20, J21, J22 = duz_dx, duz_dy, 1 + duz_dz
    return (
        J00 * (J11 * J22 - J12 * J21)
        - J01 * (J10 * J22 - J12 * J20)
        + J02 * (J10 * J21 - J11 * J20)
    )


def compute_folding_rate(flow):
    det = jacobian_determinant(flow)
    return 100.0 * (det <= 0).sum().item() / det.numel()


def compute_std_jacobian(flow):
    return torch.std(torch.abs(jacobian_determinant(flow))).item()


def hard_dice_per_class(pred, target, num_classes=4, eps=1e-6):
    if pred.ndim == 5:
        pred = pred[:, 0]
    if target.ndim == 5:
        target = target[:, 0]
    scores = []
    for c in range(1, num_classes):
        p = (pred == c).float()
        t = (target == c).float()
        intersection = (p * t).sum(dim=(1, 2, 3))
        denominator = p.sum(dim=(1, 2, 3)) + t.sum(dim=(1, 2, 3))
        scores.append(((2.0 * intersection + eps) / (denominator + eps)).mean())
    return torch.stack(scores)
