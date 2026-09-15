import torch
import torch.nn as nn

from .decoder import RegistrationDecoder
from .encoder import RegistrationEncoder
from .temporal import BTMF
from .warp import SpatialWarp3D


class TAMCARMorph(nn.Module):
    CONFIGS = {
        "light": {"dims": [24, 48, 96, 192], "depths": [2, 2, 2, 2]},
        "base": {"dims": [48, 96, 192, 384], "depths": [2, 2, 2, 2]},
    }

    def __init__(self, model_size="base", use_temporal_delta=True):
        super().__init__()
        model_size = model_size.lower()
        if model_size not in self.CONFIGS:
            raise ValueError(f"Unknown model_size={model_size!r}.")
        cfg = self.CONFIGS[model_size]
        self.model_size = model_size
        self.dims = cfg["dims"]
        self.depths = cfg["depths"]
        self.use_temporal_delta = bool(use_temporal_delta)
        self.backbone = RegistrationEncoder(dims=self.dims, depths=self.depths)
        self.temporal_mamba = BTMF(dim=self.dims[3])
        self.bottleneck_norm = nn.InstanceNorm3d(self.dims[3]) if self.use_temporal_delta else None
        self.decoder = RegistrationDecoder(dims=self.dims, use_temporal_delta=self.use_temporal_delta)
        self.warper = SpatialWarp3D(align_corners=True)

    def encode_sequence(self, sequence):
        if sequence.ndim != 6:
            raise ValueError(f"Expected [B,T,C,D,H,W], got {tuple(sequence.shape)}.")
        b, t, c, d, h, w = sequence.shape
        if t < 1 or t % 2 == 0:
            raise ValueError("Temporal sequence length must be positive and odd.")
        if c != 1:
            raise ValueError("RegistrationEncoder expects one input channel.")
        flat = sequence.reshape(b * t, c, d, h, w).contiguous()
        features = self.backbone(flat)
        if len(features) != 4:
            raise RuntimeError("RegistrationEncoder must return four feature levels.")
        return [
            feature.reshape(b, t, feature.shape[1], feature.shape[2], feature.shape[3], feature.shape[4]).contiguous()
            for feature in features
        ]

    @staticmethod
    def _validate_sequences(fixed_seq, moving_seq):
        if fixed_seq.ndim != 6 or moving_seq.ndim != 6:
            raise ValueError("Sequences must be [B,T,C,D,H,W].")
        if fixed_seq.shape[0] != moving_seq.shape[0] or fixed_seq.shape[2:] != moving_seq.shape[2:]:
            raise ValueError("Batch, channel and spatial dimensions must match.")
        if fixed_seq.shape[1] % 2 == 0 or moving_seq.shape[1] % 2 == 0:
            raise ValueError("Temporal length must be odd for both inputs.")
        if fixed_seq.device != moving_seq.device or fixed_seq.dtype != moving_seq.dtype:
            raise ValueError("Inputs must share device and dtype.")

    def forward(self, fixed_seq, moving_seq):
        self._validate_sequences(fixed_seq, moving_seq)
        fixed_mid = fixed_seq.shape[1] // 2
        moving_mid = moving_seq.shape[1] // 2
        fixed_features = self.encode_sequence(fixed_seq)
        moving_features = self.encode_sequence(moving_seq)
        h_ed = self.temporal_mamba(fixed_features[3])
        h_es = self.temporal_mamba(moving_features[3])
        temporal_delta = self.bottleneck_norm(h_es - h_ed) if self.use_temporal_delta else None
        fixed_center = [f[:, fixed_mid].contiguous() for f in fixed_features[:3]] + [h_ed]
        moving_center = [f[:, moving_mid].contiguous() for f in moving_features[:3]] + [h_es]
        flow = self.decoder(fixed_center, moving_center, temporal_delta=temporal_delta)
        moving_image = moving_seq[:, moving_mid].contiguous()
        warped = self.warper(moving_image, flow)
        return warped, flow
