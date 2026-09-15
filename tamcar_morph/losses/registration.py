import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class RegistrationLoss(nn.Module):
    def __init__(self, window_size=9, smoothness_weight=1.0, eps=1e-5):
        super().__init__()
        if window_size <= 0 or window_size % 2 == 0:
            raise ValueError("window_size must be a positive odd integer.")
        if smoothness_weight < 0:
            raise ValueError("smoothness_weight must be non-negative.")
        self.window_size = int(window_size)
        self.smoothness_weight = float(smoothness_weight)
        self.eps = float(eps)

    def compute_local_sums(self, I, J, filt, stride, padding, window):
        I2, J2, IJ = I * I, J * J, I * J
        if I.ndim == 4:
            conv = F.conv2d
        elif I.ndim == 5:
            conv = F.conv3d
        else:
            raise ValueError("Expected 2D or 3D image tensors.")
        I_sum = conv(I, filt, stride=stride, padding=padding)
        J_sum = conv(J, filt, stride=stride, padding=padding)
        I2_sum = conv(I2, filt, stride=stride, padding=padding)
        J2_sum = conv(J2, filt, stride=stride, padding=padding)
        IJ_sum = conv(IJ, filt, stride=stride, padding=padding)
        window_volume = math.prod(window)
        u_I = I_sum / window_volume
        u_J = J_sum / window_volume
        cross = IJ_sum - u_J * I_sum - u_I * J_sum + u_I * u_J * window_volume
        I_var = I2_sum - 2.0 * u_I * I_sum + u_I.square() * window_volume
        J_var = J2_sum - 2.0 * u_J * J_sum + u_J.square() * window_volume
        return I_var, J_var, cross

    def local_ncc(self, fixed, warped):
        if fixed.shape != warped.shape:
            raise ValueError("fixed and warped must have identical shapes.")
        ndims = fixed.ndim - 2
        if ndims not in (2, 3):
            raise ValueError("Expected 2D or 3D image tensors.")
        window = [self.window_size] * ndims
        filt = torch.ones((1, 1, *window), device=fixed.device, dtype=fixed.dtype)
        padding = (self.window_size // 2,) * ndims
        stride = (1,) * ndims
        I_var, J_var, cross = self.compute_local_sums(fixed, warped, filt, stride, padding, window)
        cc = cross.square() / (I_var * J_var + self.eps)
        return 1.0 - cc.mean()

    def displacement_smoothness(self, flow):
        if flow.ndim != 5 or flow.shape[1] != 3:
            raise ValueError("flow must have shape [B,3,D,H,W].")
        dx = flow[:, :, :, 1:, :] - flow[:, :, :, :-1, :]
        dy = flow[:, :, 1:, :, :] - flow[:, :, :-1, :, :]
        dz = flow[:, :, :, :, 1:] - flow[:, :, :, :, :-1]
        return (dx.square().mean() + dy.square().mean() + dz.square().mean()) / 3.0

    def forward(self, fixed, warped, flow):
        similarity_loss = self.local_ncc(fixed, warped)
        smoothness_loss = self.displacement_smoothness(flow)
        total_loss = similarity_loss + self.smoothness_weight * smoothness_loss
        return total_loss, similarity_loss, smoothness_loss
