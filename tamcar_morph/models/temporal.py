import torch
import torch.nn as nn

from mamba_ssm import Mamba


class BTMF(nn.Module):
    def __init__(self, dim, num_layers=2, bimamba_type="v2", freeze_unused_s=True):
        super().__init__()
        self.dim = dim
        self.num_layers = num_layers
        self.bimamba_type = bimamba_type
        self.adapter = nn.Sequential(
            nn.Conv3d(dim, dim, 1),
            nn.InstanceNorm3d(dim),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.norm = nn.LayerNorm(dim)
        mamba_kwargs = {
            "d_model": dim,
            "d_state": 16,
            "d_conv": 2,
            "expand": 2,
            "bimamba_type": bimamba_type,
            "nslices": 1,
        }
        self.st_mamba_blocks = nn.ModuleList([Mamba(**mamba_kwargs) for _ in range(num_layers)])
        self.proj = nn.Linear(dim, dim)
        if freeze_unused_s and bimamba_type == "v2":
            self._freeze_unused_s_branch()

    def _freeze_unused_s_branch(self):
        keys = ("A_s_log", "D_s", "conv1d_s", "x_proj_s", "dt_proj_s")
        for name, param in self.named_parameters():
            if any(key in name for key in keys):
                param.requires_grad_(False)

    def forward(self, x):
        if x.ndim != 6:
            raise ValueError(f"Expected [B,T,C,D,H,W], got {tuple(x.shape)}.")
        b, t, c, d, h, w = x.shape
        if c != self.dim:
            raise ValueError(f"Expected C={self.dim}, got C={c}.")
        if t < 1 or t % 2 == 0:
            raise ValueError("Temporal length must be positive and odd.")
        adapted = self.adapter(x.reshape(b * t, c, d, h, w)).reshape(b, t, c, d, h, w)
        seq = adapted.permute(0, 3, 4, 5, 1, 2).reshape(b, d * h * w * t, c)
        out = self.norm(seq)
        for block in self.st_mamba_blocks:
            out = block(out)
        out = self.proj(out)
        out = out.reshape(b, d, h, w, t, c).permute(0, 4, 5, 1, 2, 3).contiguous()
        return out[:, t // 2].contiguous()
