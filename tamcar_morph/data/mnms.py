"""M&Ms Cine MRI dual-sequence DataLoader compatible with the user's ACDC model.

Input NIfTI convention: [X, Y, Z, T]
Network convention:     [T, 1, D, H, W] = [T, 1, Z, X, Y]

The loader deliberately preserves acquisition-axis ordering (no canonical
reorientation). This matches the array-axis convention used by the supplied
ACDC_Dual_Sequence_Loader, but it does NOT remove the physical obliquity of
M&Ms acquisitions. See notes at the end of this file.

Modes:
  native    : no spatial resampling; center crop/pad to target_shape
  xy_align  : resample raw X/Y axes to target_xy_spacing; preserve native Z
  xyz_align : resample raw X/Y to target_xy_spacing and raw Z to target_z_spacing

Normalization:
  minmax        : per-frame 3D min-max, matching the supplied ACDC loader
  robust_minmax : clip each frame to configured percentiles, then min-max

Labels are remapped from M&Ms convention to ACDC convention:
  M&Ms 0=BG, 1=LV, 2=MYO, 3=RV -> ACDC 0=BG, 1=RV, 2=MYO, 3=LV

This module returns the same core keys/shapes as ACDC_Dual_Sequence_Loader,
so it can be wrapped by the existing TemporalNeighborWrapper.
"""

from __future__ import annotations

import glob
import os
import random
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import nibabel as nib
import numpy as np
import pandas as pd
import torch
from scipy.ndimage import zoom as ndi_zoom
from torch.utils.data import Dataset


DEFAULT_MNM_ROOT = None
DEFAULT_MNM_METADATA_FILENAME = (
    "211230_MnMs_Dataset_information_diagnosis_opendataset.csv"
)
DEFAULT_TARGET_XY_SPACING = (1.4843800067901611, 1.4843800067901611)
DEFAULT_TARGET_Z_SPACING = 10.0
DEFAULT_TARGET_SHAPE = (16, 128, 128)
DEFAULT_SEQ_LEN = 7


def _norm_col(value: str) -> str:
    return "".join(ch for ch in str(value).lower() if ch.isalnum())


def _norm_pid(value) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip().upper()
    if text.endswith(".0"):
        text = text[:-2]
    return text


def _pick_nifti(case_dir: Path, stem: str) -> Path:
    """Find exactly one <stem>.nii or <stem>.nii.gz file."""
    options = [case_dir / f"{stem}.nii", case_dir / f"{stem}.nii.gz"]
    found = [p for p in options if p.is_file()]
    if len(found) == 1:
        return found[0]
    if len(found) == 0:
        raise FileNotFoundError(
            f"Could not find {stem}.nii or {stem}.nii.gz in {case_dir}"
        )
    raise RuntimeError(f"Both .nii and .nii.gz exist for {stem} in {case_dir}")


def _resolve_split_dir(root: Path, split: str) -> Path:
    key = str(split).strip().lower()
    candidates = {
        "test": [root / "Testing", root / "testing", root / "test"],
        "testing": [root / "Testing", root / "testing", root / "test"],
        "val": [root / "Validation", root / "validation", root / "val"],
        "validation": [root / "Validation", root / "validation", root / "val"],
        "train": [root / "Training" / "Labeled", root / "Training" / "labeled"],
        "training": [root / "Training" / "Labeled", root / "Training" / "labeled"],
        "train_labeled": [root / "Training" / "Labeled", root / "Training" / "labeled"],
        "unlabeled": [root / "Training" / "Unlabeled", root / "Training" / "unlabeled"],
    }
    if key not in candidates:
        raise ValueError(
            f"Unsupported split={split!r}. Choose test, validation, train_labeled, or unlabeled."
        )
    for path in candidates[key]:
        if path.is_dir():
            return path
    raise FileNotFoundError(
        f"Could not resolve M&Ms split {split!r} under {root}. "
        f"Available root directories: {[p.name for p in root.iterdir() if p.is_dir()] if root.is_dir() else 'root missing'}"
    )


class MnM_Dual_Sequence_Loader(Dataset):
    """M&Ms Dataset with ACDC-compatible dual ED/ES temporal inputs.

    Parameters
    ----------
    root_dir:
        M&Ms root containing Testing/, Validation/, and Training/.
    split:
        'test' (default), 'validation', 'train_labeled', or 'unlabeled'.
    metadata_csv:
        Official M&Ms Metadata CSV, or the previously generated mapping CSV.
    preprocess_mode:
        'native', 'xy_align', or 'xyz_align'.
    crop_mode:
        Currently only 'center'. Image-based crop localization is intentionally
        not enabled until a separately validated method is selected.
    normalization:
        'minmax' (ACDC-matched) or 'robust_minmax'.
    target_xy_spacing:
        Physical spacing for raw X/Y axes in mm. Derived from ACDC train median.
    target_z_spacing:
        Used only by xyz_align. Default is 10 mm (ACDC train median).
    use_jitter:
        Optional moving-window temporal jitter; leave False for evaluation.
    strict_affine:
        Raise if image and 4D GT affine/shape do not match.
    """

    VALID_PREPROCESS_MODES = ("native", "xy_align", "xyz_align")
    VALID_NORMALIZATIONS = ("minmax", "robust_minmax")

    def __init__(
        self,
        root_dir: str | Path | None = DEFAULT_MNM_ROOT,
        split: str = "test",
        metadata_csv: Optional[str | Path] = None,
        target_shape: Sequence[int] = DEFAULT_TARGET_SHAPE,
        seq_len: int = DEFAULT_SEQ_LEN,
        mode: str = "test",
        use_jitter: bool = False,
        jitter_range: int = 1,
        preprocess_mode: str = "xy_align",
        crop_mode: str = "center",
        normalization: str = "minmax",
        target_xy_spacing: Sequence[float] = DEFAULT_TARGET_XY_SPACING,
        target_z_spacing: float = DEFAULT_TARGET_Z_SPACING,
        robust_percentiles: Tuple[float, float] = (0.5, 99.5),
        strict_affine: bool = True,
        verbose: bool = True,
    ):
        super().__init__()

        if root_dir is None:
            raise ValueError(
                "root_dir is required. Set it to the directory containing the "
                "M&Ms Testing/ and Training/ folders."
            )
        self.root_dir = Path(root_dir).expanduser()
        if not self.root_dir.is_dir():
            raise FileNotFoundError(
                f"M&Ms root does not exist: {self.root_dir}. "
                "Set root_dir to the directory containing Testing/ and the metadata CSV."
            )

        self.split = str(split)
        self.split_dir = _resolve_split_dir(self.root_dir, self.split)
        self.mode = str(mode).lower().strip()
        self.seq_len = int(seq_len)
        self.half_win = self.seq_len // 2
        self.target_shape = tuple(int(x) for x in target_shape)
        self.use_jitter = bool(use_jitter)
        self.jitter_range = int(jitter_range)
        self.preprocess_mode = str(preprocess_mode).lower().strip()
        self.crop_mode = str(crop_mode).lower().strip()
        self.normalization = str(normalization).lower().strip()
        self.target_xy_spacing = tuple(float(x) for x in target_xy_spacing)
        self.target_z_spacing = float(target_z_spacing)
        self.robust_percentiles = tuple(float(x) for x in robust_percentiles)
        self.strict_affine = bool(strict_affine)
        self.verbose = bool(verbose)
        self._last_spacing_xyz: Optional[Tuple[float, float, float]] = None

        if self.seq_len < 1 or self.seq_len % 2 != 1:
            raise ValueError(f"seq_len must be a positive odd number, got {seq_len}")
        if len(self.target_shape) != 3 or any(x <= 0 for x in self.target_shape):
            raise ValueError(f"target_shape must contain 3 positive integers, got {target_shape}")
        if self.preprocess_mode not in self.VALID_PREPROCESS_MODES:
            raise ValueError(f"preprocess_mode must be one of {self.VALID_PREPROCESS_MODES}")
        if self.crop_mode != "center":
            raise ValueError("Only crop_mode='center' is implemented in this DataLoader version.")
        if self.normalization not in self.VALID_NORMALIZATIONS:
            raise ValueError(f"normalization must be one of {self.VALID_NORMALIZATIONS}")
        if len(self.target_xy_spacing) != 2 or min(self.target_xy_spacing) <= 0:
            raise ValueError("target_xy_spacing must contain two positive values in mm")
        if self.target_z_spacing <= 0:
            raise ValueError("target_z_spacing must be positive")
        if self.jitter_range < 0:
            raise ValueError("jitter_range must be non-negative")
        lo, hi = self.robust_percentiles
        if not (0 <= lo < hi <= 100):
            raise ValueError(f"Invalid robust_percentiles={self.robust_percentiles}")

        if metadata_csv is None:
            metadata_csv = self.root_dir / DEFAULT_MNM_METADATA_FILENAME
        self.metadata_csv = Path(metadata_csv)
        if not self.metadata_csv.is_file():
            raise FileNotFoundError(
                f"M&Ms metadata CSV not found: {self.metadata_csv}. "
                "Pass metadata_csv explicitly if stored elsewhere."
            )

        self.metadata = self._load_metadata(self.metadata_csv)
        self.patient_records = self._build_patient_records()
        self.patient_list = [str(r["patient_dir"]) for r in self.patient_records]
        self._record_by_pid = {r["pid"]: r for r in self.patient_records}

        if not self.patient_records:
            raise RuntimeError(
                f"No labeled M&Ms patients matched metadata in split {self.split_dir}"
            )

        if self.verbose:
            print("\n" + "=" * 76)
            print("M&Ms Dual Sequence Loader")
            print("=" * 76)
            print(f"Root             : {self.root_dir}")
            print(f"Split            : {self.split_dir} ({len(self.patient_records)} patients)")
            print(f"Metadata         : {self.metadata_csv}")
            print(f"Preprocess mode  : {self.preprocess_mode}")
            print(f"Target shape     : {self.target_shape} (D,H,W)")
            print(f"Target XY spacing: {self.target_xy_spacing} mm")
            if self.preprocess_mode == "xyz_align":
                print(f"Target Z spacing : {self.target_z_spacing} mm")
            print(f"Normalization   : {self.normalization}")
            print(f"Temporal window  : {self.seq_len} | ED/ES indexing: zero-based metadata")
            print("Acquisition-axis order is preserved; no canonical orientation is applied.")
            print("=" * 76 + "\n")

    @staticmethod
    def _load_metadata(csv_path: Path) -> pd.DataFrame:
        df = pd.read_csv(csv_path)
        cmap = {_norm_col(c): c for c in df.columns}
        id_col = cmap.get("pid") or cmap.get("externalcode")
        if id_col is None or "ed" not in cmap or "es" not in cmap:
            raise ValueError(
                "Metadata CSV must contain patient ID, ED and ES columns. "
                f"Found columns: {list(df.columns)}"
            )

        result = pd.DataFrame({
            "pid": df[id_col].map(_norm_pid),
            "ED": pd.to_numeric(df[cmap["ed"]], errors="coerce"),
            "ES": pd.to_numeric(df[cmap["es"]], errors="coerce"),
        })

        for output_col, source_names in (
            ("vendor", ("vendorname", "vendor")),
            ("centre", ("centre", "center")),
            ("pathology", ("pathology", "diagnosis")),
            ("split", ("split",)),
        ):
            source_col = next((cmap[n] for n in source_names if n in cmap), None)
            if source_col:
                result[output_col] = df[source_col].where(df[source_col].notna(), "").astype(str)
            else:
                result[output_col] = ""

        result = result[(result.pid != "") & result.ED.notna() & result.ES.notna()].copy()
        result["ED"] = result.ED.astype(int)
        result["ES"] = result.ES.astype(int)
        if result.pid.duplicated().any():
            duplicates = result.loc[result.pid.duplicated(), "pid"].tolist()
            raise ValueError(f"Duplicate patient IDs in metadata CSV: {duplicates[:10]}")
        return result.set_index("pid", drop=False)

    def _build_patient_records(self) -> List[Dict]:
        records: List[Dict] = []
        missing_metadata = []
        for case_dir in sorted(p for p in self.split_dir.iterdir() if p.is_dir()):
            pid = _norm_pid(case_dir.name)
            if pid not in self.metadata.index:
                continue
            image_path = _pick_nifti(case_dir, f"{pid}_sa")
            mask_path = _pick_nifti(case_dir, f"{pid}_sa_gt")
            row = self.metadata.loc[pid]
            records.append({
                "pid": pid,
                "patient_dir": case_dir,
                "image_path": image_path,
                "mask_path": mask_path,
                "ED": int(row["ED"]),  # M&Ms metadata is zero-based
                "ES": int(row["ES"]),  # M&Ms metadata is zero-based
                "vendor": str(row["vendor"]),
                "centre": str(row["centre"]),
                "pathology": str(row["pathology"]),
                "metadata_split": str(row["split"]),
            })

        if not records:
            raise RuntimeError(
                f"No patient folders in {self.split_dir} matched IDs in {self.metadata_csv}. "
                "Check root_dir, split and patient naming."
            )
        return records

    def __len__(self) -> int:
        return len(self.patient_records)

    def _record_from_patient_dir(self, patient_dir: str | Path) -> Dict:
        pid = _norm_pid(Path(patient_dir).name)
        if pid not in self._record_by_pid:
            # Used only by neighbor wrappers for patients in this dataset split.
            raise KeyError(f"Patient {pid} is not in this dataset split")
        return self._record_by_pid[pid]

    def _read_metadata(self, patient_dir: str | Path) -> Dict[str, int]:
        """Return ACDC-compatible 1-based metadata for TemporalNeighborWrapper.

        The official M&Ms CSV is zero-based. This method adds one solely because
        the existing notebook TemporalNeighborWrapper subtracts one internally.
        __getitem__ uses the original zero-based record values directly.
        """
        record = self._record_from_patient_dir(patient_dir)
        return {"ED": record["ED"] + 1, "ES": record["ES"] + 1}

    @staticmethod
    def _get_spacing_xyz(image) -> Tuple[float, float, float]:
        """Read spatial zooms and convert known NIfTI units to millimetres.

        The uploaded M&Ms audit found xyzt_units='unknown' for these files,
        while the stored zoom values agree with the affine column norms and
        the dataset's physical-spacing convention. For that dataset, unknown
        is therefore treated as mm and a warning is emitted once per process.
        """
        zooms = tuple(float(x) for x in image.header.get_zooms()[:3])
        if len(zooms) != 3 or any((not np.isfinite(x) or x <= 0) for x in zooms):
            raise ValueError(f"Invalid NIfTI spatial zooms: {zooms}")
        try:
            spatial_unit = image.header.get_xyzt_units()[0]
        except Exception:
            spatial_unit = "unknown"
        unit_scale = {"mm": 1.0, "meter": 1000.0, "micron": 0.001}
        if spatial_unit in unit_scale:
            scale = unit_scale[spatial_unit]
        else:
            scale = 1.0
            if not getattr(MnM_Dual_Sequence_Loader, "_warned_unknown_units", False):
                warnings.warn(
                    "M&Ms NIfTI spatial unit code is unknown. Using header zoom values "
                    "as millimetres, consistent with the uploaded M&Ms audit and its "
                    "affine-derived spacings. Verify this assumption if using another release.",
                    RuntimeWarning,
                )
                MnM_Dual_Sequence_Loader._warned_unknown_units = True
        return tuple(float(x * scale) for x in zooms)

    def _resample_factors_dhw(self, spacing_xyz: Sequence[float]) -> Tuple[float, float, float]:
        sx, sy, sz = (float(x) for x in spacing_xyz)
        if self.preprocess_mode == "native":
            return 1.0, 1.0, 1.0
        fx = sx / self.target_xy_spacing[0]
        fy = sy / self.target_xy_spacing[1]
        fz = 1.0
        if self.preprocess_mode == "xyz_align":
            fz = sz / self.target_z_spacing
        # Network axes are D=raw Z, H=raw X, W=raw Y.
        return fz, fx, fy

    def _normalize_frame(self, volume: np.ndarray) -> np.ndarray:
        volume = np.asarray(volume, dtype=np.float32)
        if not np.isfinite(volume).all():
            raise ValueError("Image frame contains NaN or Inf values")

        if self.normalization == "robust_minmax":
            lo, hi = np.percentile(volume, self.robust_percentiles)
            volume = np.clip(volume, lo, hi)

        value_min = float(volume.min())
        value_max = float(volume.max())
        value_range = value_max - value_min
        if value_range <= 1e-8:
            return np.zeros_like(volume, dtype=np.float32)
        return ((volume - value_min) / value_range).astype(np.float32, copy=False)

    def _center_crop_or_pad(self, volume: np.ndarray) -> np.ndarray:
        if volume.ndim != 3:
            raise ValueError(f"Expected [D,H,W] volume, got {volume.shape}")
        td, th, tw = self.target_shape
        d, h, w = volume.shape
        pd = max(0, td - d)
        ph = max(0, th - h)
        pw = max(0, tw - w)
        if pd or ph or pw:
            volume = np.pad(
                volume,
                ((pd // 2, pd - pd // 2),
                 (ph // 2, ph - ph // 2),
                 (pw // 2, pw - pw // 2)),
                mode="constant", constant_values=0,
            )
        d, h, w = volume.shape
        sd = max(0, (d - td) // 2)
        sh = max(0, (h - th) // 2)
        sw = max(0, (w - tw) // 2)
        result = volume[sd:sd + td, sh:sh + th, sw:sw + tw]
        if result.shape != self.target_shape:
            raise RuntimeError(f"Crop/pad produced {result.shape}, expected {self.target_shape}")
        return np.ascontiguousarray(result)

    def _preprocess(
        self,
        volume_dhw: np.ndarray,
        is_mask: bool = False,
        spacing_xyz: Optional[Sequence[float]] = None,
    ) -> torch.Tensor:
        """Preprocess one native [D,H,W] frame and return [1,D,H,W]."""
        if spacing_xyz is None:
            spacing_xyz = self._last_spacing_xyz
        if spacing_xyz is None:
            raise RuntimeError("No patient spacing is available for preprocessing")

        arr = np.asarray(volume_dhw)
        if arr.ndim != 3:
            raise ValueError(f"Expected 3D [D,H,W] input, got {arr.shape}")

        if is_mask:
            arr = self._map_mnm_labels(arr)
            factors = self._resample_factors_dhw(spacing_xyz)
            if any(abs(f - 1.0) > 1e-7 for f in factors):
                arr = ndi_zoom(
                    arr.astype(np.uint8, copy=False), factors,
                    order=0, mode="nearest", prefilter=False,
                )
            arr = self._center_crop_or_pad(arr.astype(np.uint8, copy=False))
            tensor = torch.from_numpy(arr.astype(np.int64, copy=False)).long()
        else:
            arr = self._normalize_frame(arr)
            factors = self._resample_factors_dhw(spacing_xyz)
            if any(abs(f - 1.0) > 1e-7 for f in factors):
                arr = ndi_zoom(
                    arr, factors, order=1, mode="nearest", prefilter=False,
                ).astype(np.float32, copy=False)
            arr = self._center_crop_or_pad(arr.astype(np.float32, copy=False))
            tensor = torch.from_numpy(arr).float()

        return tensor.unsqueeze(0).contiguous()

    @staticmethod
    def _map_mnm_labels(mask_xyz_or_dhw: np.ndarray) -> np.ndarray:
        rounded = np.rint(mask_xyz_or_dhw)
        if not np.allclose(mask_xyz_or_dhw, rounded, atol=1e-3, rtol=0):
            raise ValueError("Ground-truth mask contains non-integer label values")
        labels = rounded.astype(np.int16, copy=False)
        unique = np.unique(labels)
        if not np.isin(unique, np.array([0, 1, 2, 3])).all():
            raise ValueError(f"Unexpected M&Ms mask labels: {unique.tolist()}")
        # M&Ms: 1=LV, 2=MYO, 3=RV; ACDC: 1=RV, 2=MYO, 3=LV
        mapped = np.zeros(labels.shape, dtype=np.uint8)
        mapped[labels == 1] = 3
        mapped[labels == 2] = 2
        mapped[labels == 3] = 1
        return mapped

    def _circular_window_indices(self, center_idx: int, num_frames: int) -> List[int]:
        if num_frames <= 0:
            raise ValueError(f"num_frames must be positive, got {num_frames}")
        center_idx = int(center_idx) % int(num_frames)
        return [
            (center_idx + offset) % num_frames
            for offset in range(-self.half_win, self.half_win + 1)
        ]

    def _load_nifti(self, path: str | Path, is_mask: bool = False) -> np.ndarray:
        """Compatibility helper for TemporalNeighborWrapper; returns full [T,D,H,W].

        The normal __getitem__ path does NOT call this method: it reads only the
        required frame slices from the NIfTI proxy to avoid loading all Cine frames.
        """
        image = nib.load(str(path))
        self._last_spacing_xyz = self._get_spacing_xyz(image)
        data = np.asanyarray(image.dataobj)
        if data.ndim == 4:
            data = np.transpose(data, (3, 2, 0, 1))
        elif data.ndim == 3:
            data = np.transpose(data, (2, 0, 1))
        else:
            raise ValueError(f"Expected 3D/4D NIfTI at {path}, found shape {data.shape}")
        if is_mask:
            return data.astype(np.int16, copy=False)
        return data.astype(np.float32, copy=False)

    def _load_frame_dhw(self, image, frame_idx: int) -> np.ndarray:
        # ArrayProxy slicing reads one frame rather than the entire 4D Cine.
        frame_xyz = np.asarray(image.dataobj[..., int(frame_idx)], dtype=np.float32)
        if frame_xyz.ndim != 3:
            raise ValueError(f"Expected XYZ frame, got {frame_xyz.shape}")
        return np.ascontiguousarray(np.transpose(frame_xyz, (2, 0, 1)))

    def _load_mask_frame_dhw(self, mask_image, frame_idx: int) -> np.ndarray:
        frame_xyz = np.asarray(mask_image.dataobj[..., int(frame_idx)])
        if frame_xyz.ndim != 3:
            raise ValueError(f"Expected XYZ GT frame, got {frame_xyz.shape}")
        return np.ascontiguousarray(np.transpose(frame_xyz, (2, 0, 1)))

    def __getitem__(self, idx: int) -> Dict:
        record = self.patient_records[int(idx)]
        pid = record["pid"]
        image_path = record["image_path"]
        mask_path = record["mask_path"]

        cine_img = nib.load(str(image_path))
        if len(cine_img.shape) != 4:
            raise ValueError(f"M&Ms Cine must be 4D, got {cine_img.shape} for {pid}")
        x, y, z, num_frames = map(int, cine_img.shape)
        spacing_xyz = self._get_spacing_xyz(cine_img)
        self._last_spacing_xyz = spacing_xyz

        ed_idx = int(record["ED"])  # M&Ms CSV already zero-based
        es_idx = int(record["ES"])
        if not (0 <= ed_idx < num_frames and 0 <= es_idx < num_frames):
            raise IndexError(
                f"Invalid ED/ES for {pid}: ED={ed_idx}, ES={es_idx}, T={num_frames}"
            )
        if ed_idx == es_idx:
            raise ValueError(f"ED and ES are identical for {pid}: {ed_idx}")

        fixed_center_idx = ed_idx
        if self.mode == "train" and self.use_jitter and self.jitter_range > 0:
            shift = int(np.random.randint(-self.jitter_range, self.jitter_range + 1))
        else:
            shift = 0
        moving_center_idx = (es_idx + shift) % num_frames

        fixed_t_idxs = self._circular_window_indices(fixed_center_idx, num_frames)
        moving_t_idxs = self._circular_window_indices(moving_center_idx, num_frames)
        unique_indices = sorted(set(fixed_t_idxs + moving_t_idxs))

        processed_frames = {}
        for frame_idx in unique_indices:
            frame_dhw = self._load_frame_dhw(cine_img, frame_idx)
            processed_frames[frame_idx] = self._preprocess(
                frame_dhw, is_mask=False, spacing_xyz=spacing_xyz
            )

        fixed_seq = torch.stack([processed_frames[i] for i in fixed_t_idxs], dim=0)
        moving_seq = torch.stack([processed_frames[i] for i in moving_t_idxs], dim=0)
        mid = self.half_win
        fixed_center = fixed_seq[mid].contiguous()
        moving_center = moving_seq[mid].contiguous()

        gt_img = nib.load(str(mask_path))
        if len(gt_img.shape) != 4:
            raise ValueError(f"M&Ms 4D GT must be 4D, got {gt_img.shape} for {pid}")
        if tuple(gt_img.shape) != tuple(cine_img.shape):
            raise ValueError(
                f"Image/GT Shape mismatch for {pid}: {cine_img.shape} vs {gt_img.shape}"
            )
        affine_equal = np.allclose(cine_img.affine, gt_img.affine, atol=1e-4, rtol=0)
        if self.strict_affine and not affine_equal:
            raise ValueError(f"Image/GT affine mismatch for {pid}")

        fixed_gt_native = self._load_mask_frame_dhw(gt_img, ed_idx)
        moving_gt_native = self._load_mask_frame_dhw(gt_img, es_idx)
        fixed_gt = self._preprocess(
            fixed_gt_native, is_mask=True, spacing_xyz=spacing_xyz
        )
        moving_gt = self._preprocess(
            moving_gt_native, is_mask=True, spacing_xyz=spacing_xyz
        )

        fz, fx, fy = self._resample_factors_dhw(spacing_xyz)
        sx, sy, sz = spacing_xyz

        # ndi_zoom(grid_mode=False) maps first and last voxel centres exactly
        # to the first and last input voxel centres. Because output dimensions
        # are rounded to integers, the realised spacing can differ slightly
        # from the requested target. Report the realised (not nominal) spacing
        # so HD95 is measured in the correct physical units for this output grid.
        out_x = max(1, int(round(x * fx)))
        out_y = max(1, int(round(y * fy)))
        out_z = max(1, int(round(z * fz)))

        def realised_spacing(src_n, out_n, src_spacing, nominal_target):
            if src_n <= 1 or out_n <= 1:
                return float(nominal_target if abs(out_n - src_n) > 0 else src_spacing)
            return float(src_spacing * (src_n - 1) / (out_n - 1))

        out_sx = realised_spacing(
            x, out_x, sx,
            self.target_xy_spacing[0] if self.preprocess_mode != "native" else sx,
        )
        out_sy = realised_spacing(
            y, out_y, sy,
            self.target_xy_spacing[1] if self.preprocess_mode != "native" else sy,
        )
        out_sz = realised_spacing(
            z, out_z, sz,
            self.target_z_spacing if self.preprocess_mode == "xyz_align" else sz,
        )
        output_spacing_dhw = (out_sz, out_sx, out_sy)

        # Return same core interface as ACDC loader + explicit metadata for evaluation.
        return {
            "fixed_seq": fixed_seq,
            "moving_seq": moving_seq,
            "fixed": fixed_center,
            "moving": moving_center,
            "fixed_gt": fixed_gt,
            "moving_gt": moving_gt,
            "p_id": pid,
            "ed_idx": int(ed_idx),
            "es_idx": int(es_idx),
            "fixed_center_idx": int(fixed_center_idx),
            "moving_center_idx": int(moving_center_idx),
            "jitter_shift": int(shift),
            "fixed_t_idxs": torch.tensor(fixed_t_idxs, dtype=torch.long),
            "moving_t_idxs": torch.tensor(moving_t_idxs, dtype=torch.long),
            "vendor": record["vendor"],
            "centre": record["centre"],
            "pathology": record["pathology"],
            "source_spacing_xyz": torch.tensor(spacing_xyz, dtype=torch.float32),
            "voxel_spacing_dhw": torch.tensor(output_spacing_dhw, dtype=torch.float32),
            "resample_factors_dhw": torch.tensor((fz, fx, fy), dtype=torch.float32),
            "preprocess_mode": self.preprocess_mode,
            "normalization": self.normalization,
            "image_gt_affine_equal": bool(affine_equal),
            "num_frames": int(num_frames),
        }


# -----------------------------------------------------------------------------
# Minimal smoke test helper
# -----------------------------------------------------------------------------
def smoke_test_mnm_dataset(dataset: MnM_Dual_Sequence_Loader, n: int = 3) -> None:
    """Load a few patients and assert that the model-facing tensors are valid."""
    n = min(int(n), len(dataset))
    expected_seq = (dataset.seq_len, 1, *dataset.target_shape)
    expected_vol = (1, *dataset.target_shape)
    print(f"Running M&Ms DataLoader smoke test on {n} patient(s)...")
    for i in range(n):
        sample = dataset[i]
        assert tuple(sample["fixed_seq"].shape) == expected_seq, sample["fixed_seq"].shape
        assert tuple(sample["moving_seq"].shape) == expected_seq, sample["moving_seq"].shape
        assert tuple(sample["fixed_gt"].shape) == expected_vol, sample["fixed_gt"].shape
        assert tuple(sample["moving_gt"].shape) == expected_vol, sample["moving_gt"].shape
        assert sample["fixed_seq"].dtype == torch.float32
        assert sample["moving_seq"].dtype == torch.float32
        labels = torch.unique(torch.cat([
            sample["fixed_gt"].reshape(-1), sample["moving_gt"].reshape(-1)
        ])).tolist()
        if not set(labels).issubset({0, 1, 2, 3}):
            raise AssertionError(f"Unexpected mapped labels for {sample['p_id']}: {labels}")
        if sample["fixed_gt"].sum() == 0 or sample["moving_gt"].sum() == 0:
            raise AssertionError(f"Empty ED/ES GT after preprocessing for {sample['p_id']}")
        print(
            f"  [{i+1}/{n}] {sample['p_id']} | "
            f"fixed={tuple(sample['fixed_seq'].shape)} | "
            f"moving={tuple(sample['moving_seq'].shape)} | "
            f"labels={labels} | "
            f"spacing_DHW={sample['voxel_spacing_dhw'].tolist()} | "
            f"vendor={sample['vendor']}"
        )
    print("Smoke test passed.")


if __name__ == "__main__":
    print("This file defines MnM_Dual_Sequence_Loader. Import it from your Python application or notebook.")
