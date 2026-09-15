import torch.nn as nn


class TemporalDifferenceFusion(nn.Module):
    def __init__(self, dim, enabled=True):
        super().__init__()
        self.enabled = bool(enabled)
        self.norm = nn.InstanceNorm3d(dim) if self.enabled else None

    def forward(self, h_ed, h_es):
        if not self.enabled:
            return None
        return self.norm(h_es - h_ed)
