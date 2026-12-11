import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import binary_erosion, distance_transform_edt
from scipy.ndimage import generate_binary_structure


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


# HD95 implementation copied from the supplied acdc_hd95.py reference.
# All arrays use the network's [D, H, W] axis order and spacing in mm.
LABELS = {1: "RV cavity", 2: "Myocardium", 3: "LV cavity"}


def validate_segmentation(array):
    """Reject probabilities, fractional labels and unexpected label IDs."""
    array = np.asarray(array)
    if array.ndim != 3 or not np.all(np.isfinite(array)):
        raise ValueError("Expected a finite 3-D segmentation.")
    if not np.array_equal(array, np.rint(array)):
        raise ValueError(
            "Fractional labels: warp segmentations with nearest neighbour."
        )
    if not np.all(np.isin(array, (0, 1, 2, 3))):
        raise ValueError("Expected ACDC labels 0, 1, 2, 3.")
    return array.astype(np.uint8)


def surface_hd95_mm(mask_a, mask_b, spacing_mm):
    """One binary structure: pooled symmetric surface HD95, in mm."""
    a, b = np.asarray(mask_a, dtype=bool), np.asarray(mask_b, dtype=bool)
    spacing = np.asarray(spacing_mm, dtype=float)
    if a.ndim != 3 or a.shape != b.shape:
        raise ValueError("Masks must have the same 3-D shape and aligned geometry.")
    if (
        spacing.shape != (3,)
        or not np.all(np.isfinite(spacing))
        or np.any(spacing <= 0)
    ):
        raise ValueError("Provide three positive spacings in array-axis order.")
    if not a.any() or not b.any():
        raise ValueError("HD95 undefined: at least one mask is empty.")
    connectivity = generate_binary_structure(3, 1)
    surface_a = a ^ binary_erosion(a, structure=connectivity, border_value=0)
    surface_b = b ^ binary_erosion(b, structure=connectivity, border_value=0)
    # EDT gives the distance to the nearest zero, hence invert the surface.
    a_to_b = distance_transform_edt(~surface_b, sampling=spacing)[surface_a]
    b_to_a = distance_transform_edt(~surface_a, sampling=spacing)[surface_b]
    return float(np.percentile(np.concatenate((a_to_b, b_to_a)), 95))


def acdc_hd95(fixed_seg, warped_moving_seg, spacing_mm):
    """Evaluate aligned arrays; caller must ensure shared physical geometry."""
    fixed = validate_segmentation(fixed_seg)
    warped = validate_segmentation(warped_moving_seg)
    scores = {}
    for label, name in LABELS.items():
        try:
            scores[name] = surface_hd95_mm(
                fixed == label, warped == label, spacing_mm
            )
        except ValueError as exc:
            raise ValueError(f"Label {label} ({name}): {exc}") from exc
    return {
        "per_structure_mm": scores,
        "mean_hd95_mm": float(np.mean(list(scores.values()))),
    }
