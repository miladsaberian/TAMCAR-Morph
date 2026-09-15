# External sources

This directory contains vendored source distributions used by TAMCAR-Morph.

## Mamba

Vendored source version: `mamba_ssm 1.0.1`.

Source: SegMamba distribution, `mamba/` directory.

The vendored version is retained to reproduce the software environment used by the project. The file `mamba_ssm/modules/mamba_simple.py` contains one compatibility change: constructor validation accepts both `bimamba_type="v2"` and `bimamba_type="v3"`, matching branches already present in the vendored implementation.

Upstream references:
- SegMamba: https://github.com/ge-xing/SegMamba
- Mamba: https://github.com/state-spaces/mamba

The original license and attribution files are preserved under `external/mamba/`.

## causal-conv1d

Source: SegMamba distribution, `causal-conv1d/` directory.

No project-specific source modification is applied.

Upstream: https://github.com/Dao-AILab/causal-conv1d

The original license and attribution files are preserved under `external/causal_conv1d/`.
