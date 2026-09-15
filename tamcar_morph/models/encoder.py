import torch
import torch.nn as nn
import torch.nn.functional as F

from mamba_ssm import Mamba


class MambaLayer(nn.Module):
    def __init__(self, dim, d_state=16, d_conv=4, expand=2, num_slices=None):
        super().__init__()
        self.dim = dim
        self.norm = nn.LayerNorm(dim)
        self.mamba = Mamba(
            d_model=dim,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            bimamba_type="v3",
            nslices=num_slices,
        )

    def forward(self, x):
        if x.ndim != 5 or x.shape[1] != self.dim:
            raise ValueError(f"Expected [B,{self.dim},D,H,W], got {tuple(x.shape)}.")
        b, c = x.shape[:2]
        spatial = x.shape[2:]
        n = spatial.numel()
        flat = x.reshape(b, c, n).transpose(1, 2)
        out = self.mamba(self.norm(flat))
        out = out.transpose(1, 2).reshape(b, c, *spatial)
        return out + x


class MlpChannel(nn.Module):
    def __init__(self, hidden_size, mlp_dim):
        super().__init__()
        self.fc1 = nn.Conv3d(hidden_size, mlp_dim, 1)
        self.act = nn.GELU()
        self.fc2 = nn.Conv3d(mlp_dim, hidden_size, 1)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class GSC(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        self.proj = nn.Conv3d(in_ch, in_ch, 3, 1, 1)
        self.norm = nn.InstanceNorm3d(in_ch)
        self.act = nn.ReLU()
        self.proj2 = nn.Conv3d(in_ch, in_ch, 3, 1, 1)
        self.norm2 = nn.InstanceNorm3d(in_ch)
        self.act2 = nn.ReLU()
        self.proj3 = nn.Conv3d(in_ch, in_ch, 1, 1, 0)
        self.norm3 = nn.InstanceNorm3d(in_ch)
        self.act3 = nn.ReLU()
        self.proj4 = nn.Conv3d(in_ch, in_ch, 1, 1, 0)
        self.norm4 = nn.InstanceNorm3d(in_ch)
        self.act4 = nn.ReLU()

    def forward(self, x):
        residual = x
        x1 = self.act(self.norm(self.proj(x)))
        x1 = self.act2(self.norm2(self.proj2(x1)))
        x2 = self.act3(self.norm3(self.proj3(x)))
        x = x1 + x2
        x = self.act4(self.norm4(self.proj4(x)))
        return x + residual


class RegistrationEncoder(nn.Module):
    def __init__(
        self,
        in_chans=1,
        depths=(2, 2, 2, 2),
        dims=(48, 96, 192, 384),
        out_indices=(0, 1, 2, 3),
    ):
        super().__init__()
        if len(depths) != 4 or len(dims) != 4:
            raise ValueError("depths and dims must contain four stages.")
        self.out_indices = set(out_indices)
        self.downsample_layers = nn.ModuleList([
            nn.Sequential(nn.Conv3d(in_chans, dims[0], 7, 2, 3))
        ])
        for i in range(3):
            self.downsample_layers.append(
                nn.Sequential(
                    nn.InstanceNorm3d(dims[i]),
                    nn.Conv3d(dims[i], dims[i + 1], 2, 2),
                )
            )

        num_slices = [64, 32, 16, 8]
        self.gscs = nn.ModuleList([GSC(d) for d in dims])
        self.stages = nn.ModuleList([
            nn.Sequential(*[
                MambaLayer(dims[i], num_slices=num_slices[i])
                for _ in range(depths[i])
            ])
            for i in range(4)
        ])
        self.mlps = nn.ModuleList([MlpChannel(dims[i], 2 * dims[i]) for i in range(4)])
        for i in range(4):
            self.add_module(f"norm{i}", nn.InstanceNorm3d(dims[i]))

    def forward(self, x):
        outputs = []
        for i in range(4):
            x = self.downsample_layers[i](x)
            x = self.gscs[i](x)
            x = self.stages[i](x)
            if i in self.out_indices:
                outputs.append(self.mlps[i](getattr(self, f"norm{i}")(x)))
        return tuple(outputs)
