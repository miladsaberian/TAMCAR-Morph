# TAMCAR-Morph

TAMCAR-Morph is a temporal-context-aware Mamba-based framework for 3D cardiac deformable registration on the ACDC cine-MRI dataset.

![TAMCAR-Morph](figures/TAMCAR-Morph.jpg)

The implementation follows the accompanying paper's formulation: temporal windows are centered on end-diastole (ED) and end-systole (ES), a shared Mamba-based spatial encoder extracts hierarchical features, the deepest feature sequences are processed by Bidirectional Temporal Mamba Fusion (BTMF) using temporal-first ordering, the central ED/ES representations are combined with a normalized temporal feature difference, and a hierarchical registration decoder predicts a dense 3D displacement field.

## Repository structure

```text
TAMCAR-Morph/
├── tamcar_morph/
│   ├── models/
│   ├── data/
│   ├── losses/
│   ├── metrics/
│   ├── engine/
│   └── utils/
├── external/
│   ├── mamba/
│   └── causal_conv1d/
├── configs/
├── scripts/
└── pyproject.toml
```

## Installation

The vendored CUDA extensions must be built in an environment with a compatible NVIDIA CUDA toolkit and a PyTorch installation. From the repository root:

```bash
bash scripts/install.sh
```

The installation script installs the local `causal_conv1d` and `mamba_ssm` packages directly from `external/` and then installs TAMCAR-Morph. No `sys.path` changes, Kaggle-specific wheels, or runtime patching are required.

The tested environment used Python 3.12 and PyTorch 2.8.0 with CUDA 12.6. Exact GPU/CUDA build compatibility should be checked on the target machine before training.

## Data

The code expects the ACDC directory layout:

```text
ACDC/
├── database/
│   ├── training/
│   │   ├── patient001/
│   │   └── ...
│   └── testing/
│       ├── patient101/
│       └── ...
```

Set `train_root` and `test_root` in `configs/base.yaml` or `configs/light.yaml`.

The current experiment configuration uses:
- spatial size: `16 × 128 × 128`
- temporal window: `T = 7`
- ED window centered exactly at ED
- ES window with optional training-time jitter of at most one frame
- per-frame min-max intensity normalization
- group-stratified train/validation splitting with two validation subjects per pathology group

## Training

```bash
python scripts/train.py --config configs/base.yaml
```

For the lightweight configuration:

```bash
python scripts/train.py --config configs/light.yaml
```

Checkpoints are written to the configured output directory as `best_loss.pt`, `best_dice.pt`, and `last.pt`.

## Evaluation

```bash
python scripts/evaluate.py \
  --config configs/base.yaml \
  --checkpoint outputs/checkpoints/best_dice.pt \
  --output outputs/reports/tamcar_report.csv
```

The evaluation report includes LV, myocardium, RV, average and whole-heart Dice scores, folding rate based on non-positive Jacobian determinants, and Jacobian standard deviation.

## Model components

The public model API is:

```python
from tamcar_morph.models import TAMCARMorph, RegistrationEncoder, BTMF

model = TAMCARMorph(
    model_size="base",
    use_temporal_delta=True,
)
```

The spatial encoder is exposed as `RegistrationEncoder`. The deepest features are processed twice by the shared `BTMF`: once for the ED window and once for the ES window. The temporal module uses `bimamba_type="v2"`; the spatial encoder uses `bimamba_type="v3"`.

The temporal sequence ordering is temporal-first at the bottleneck. For each spatial location, the feature vectors across the `T` frames are adjacent in the sequence before the bidirectional Mamba blocks are applied.

## Loss

The training objective is:

```text
L_total = L_LNCC + lambda * L_smooth
```

where the similarity term is Local Normalized Cross-Correlation and the regularizer is the mean squared first-order spatial gradient of the displacement field.

```python
from tamcar_morph.losses import RegistrationLoss

criterion = RegistrationLoss(
    window_size=9,
    smoothness_weight=1.0,
)
```

## Third-party software

Vendored Mamba source: `mamba_ssm 1.0.1`; vendored causal-conv1d source: `causal_conv1d 1.0.0`. Mamba and causal-conv1d are vendored under `external/`. Provenance, upstream references, and the compatibility modification made to the vendored Mamba constructor are documented in `external/README.md`.

The `RegistrationEncoder` is inspired by and adapted from SegMamba rather than being the original SegMamba segmentation network.

## Reference

TAMCAR-Morph: A Temporal-Context-Aware Mamba-Based Framework for 3D Cardiac Deformable Registration.

The accompanying paper describes the method, including the ED/ES temporal windows, temporal-first bottleneck ordering, BTMF, normalized temporal difference, hierarchical displacement decoder, spatial transformation, and unsupervised LNCC/smoothness objective.

## Related repositories

- SegMamba: https://github.com/ge-xing/SegMamba
- FractMorph: https://github.com/shayankebriti/FractMorph
- Mamba: https://github.com/state-spaces/mamba
- causal-conv1d: https://github.com/Dao-AILab/causal-conv1d

## Inference on one ACDC patient

```bash
python scripts/infer.py \
  --config configs/base.yaml \
  --checkpoint outputs/checkpoints/best_dice.pt \
  --patient-dir /path/to/patientXXX \
  --output-dir outputs/inference
```

## Reproducibility

The repository vendors the Mamba and causal-conv1d source used by the implementation under `external/`, with versions documented in `external/README.md`. The training configuration records the temporal window, preprocessing, split strategy, and optimization settings used by the experiments.
