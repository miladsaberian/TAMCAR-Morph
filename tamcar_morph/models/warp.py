import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialWarp3D(nn.Module):
    def __init__(self, align_corners=True):
        super().__init__()
        if not align_corners:
            raise ValueError("SpatialWarp3D requires align_corners=True.")
        self.align_corners = True

    def forward(self, src, flow, mode="bilinear", padding_mode="border"):
        if src.ndim != 5:
            raise ValueError(f"src must be [B,C,D,H,W], got {tuple(src.shape)}.")
        if flow.ndim != 5 or flow.shape[1] != 3:
            raise ValueError(f"flow must be [B,3,D,H,W], got {tuple(flow.shape)}.")
        b, _, d, h, w = src.shape
        if tuple(flow.shape) != (b, 3, d, h, w):
            raise ValueError(f"Expected flow {(b,3,d,h,w)}, got {tuple(flow.shape)}.")

        dtype = src.dtype
        device = src.device
        z = torch.arange(d, device=device, dtype=dtype)
        y = torch.arange(h, device=device, dtype=dtype)
        x = torch.arange(w, device=device, dtype=dtype)
        grid_z, grid_y, grid_x = torch.meshgrid(z, y, x, indexing="ij")
        grid = torch.stack([grid_x, grid_y, grid_z], dim=-1).unsqueeze(0).expand(b, -1, -1, -1, -1)
        displacement = flow.permute(0, 2, 3, 4, 1).to(dtype=dtype)
        grid = grid + displacement
        if w > 1:
            grid[..., 0] = 2.0 * grid[..., 0] / (w - 1) - 1.0
        else:
            grid[..., 0] = 0.0
        if h > 1:
            grid[..., 1] = 2.0 * grid[..., 1] / (h - 1) - 1.0
        else:
            grid[..., 1] = 0.0
        if d > 1:
            grid[..., 2] = 2.0 * grid[..., 2] / (d - 1) - 1.0
        else:
            grid[..., 2] = 0.0
        return F.grid_sample(src, grid, mode=mode, padding_mode=padding_mode, align_corners=True)
