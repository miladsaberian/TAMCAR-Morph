import torch
import torch.nn as nn


class CustomUpBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, upsample_kernel_size=2):
        super().__init__()
        self.upsample = nn.ConvTranspose3d(
            in_channels,
            out_channels,
            kernel_size=upsample_kernel_size,
            stride=upsample_kernel_size,
        )
        self.conv_block = nn.Sequential(
            nn.Conv3d(out_channels * 2, out_channels, kernel_size, padding=1),
            nn.InstanceNorm3d(out_channels),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv3d(out_channels, out_channels, kernel_size, padding=1),
            nn.InstanceNorm3d(out_channels),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x, skip):
        x = self.upsample(x)
        if x.shape[2:] != skip.shape[2:]:
            raise ValueError(f"Spatial mismatch: {x.shape[2:]} vs {skip.shape[2:]}.")
        return self.conv_block(torch.cat([x, skip], dim=1))


class RegistrationDecoder(nn.Module):
    def __init__(self, dims=(48, 96, 192, 384), use_temporal_delta=True):
        super().__init__()
        self.use_temporal_delta = bool(use_temporal_delta)
        self.skip_adapter2 = nn.Conv3d(dims[2] * 2, dims[2], 1)
        self.skip_adapter1 = nn.Conv3d(dims[1] * 2, dims[1], 1)
        self.skip_adapter0 = nn.Conv3d(dims[0] * 2, dims[0], 1)
        bottleneck_in = dims[3] * (3 if self.use_temporal_delta else 2)
        self.up_stage3 = CustomUpBlock(bottleneck_in, dims[2])
        self.up_stage2 = CustomUpBlock(dims[2], dims[1])
        self.up_stage1 = CustomUpBlock(dims[1], dims[0])
        self.final_head = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="trilinear", align_corners=False),
            nn.Conv3d(dims[0], dims[0], 3, padding=1, bias=False),
            nn.InstanceNorm3d(dims[0]),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv3d(dims[0], 3, 3, padding=1),
        )
        nn.init.normal_(self.final_head[-1].weight, mean=0.0, std=1e-5)
        nn.init.zeros_(self.final_head[-1].bias)

    def forward(self, feats_fixed, feats_moving, temporal_delta=None):
        if self.use_temporal_delta and temporal_delta is None:
            raise ValueError("temporal_delta is required when enabled.")
        if not self.use_temporal_delta and temporal_delta is not None:
            raise ValueError("temporal_delta must be None when disabled.")
        if self.use_temporal_delta:
            x = torch.cat([feats_fixed[3], feats_moving[3], temporal_delta], dim=1)
        else:
            x = torch.cat([feats_fixed[3], feats_moving[3]], dim=1)
        s2 = self.skip_adapter2(torch.cat([feats_fixed[2], feats_moving[2]], dim=1))
        x = self.up_stage3(x, s2)
        s1 = self.skip_adapter1(torch.cat([feats_fixed[1], feats_moving[1]], dim=1))
        x = self.up_stage2(x, s1)
        s0 = self.skip_adapter0(torch.cat([feats_fixed[0], feats_moving[0]], dim=1))
        x = self.up_stage1(x, s0)
        return self.final_head(x)
