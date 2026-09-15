import glob
import os

import nibabel as nib
import numpy as np
import torch
from torch.utils.data import Dataset


class ACDC_Dual_Sequence_Dataset(Dataset):
    def __init__(
        self,
        patient_list,
        target_shape=(16, 128, 128),
        seq_len=7,
        mode="train",
        use_jitter=True,
        jitter_range=1,
    ):
        super().__init__()
        if seq_len < 1 or seq_len % 2 == 0:
            raise ValueError("seq_len must be a positive odd integer.")
        if jitter_range < 0:
            raise ValueError("jitter_range must be non-negative.")

        self.patient_list = list(patient_list)
        self.target_shape = tuple(target_shape)
        self.seq_len = int(seq_len)
        self.mode = str(mode).lower()
        self.use_jitter = bool(use_jitter)
        self.jitter_range = int(jitter_range)
        self.half_win = self.seq_len // 2

    def __len__(self):
        return len(self.patient_list)

    def _load_nifti(self, path, is_mask=False):
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        data = nib.load(path).get_fdata()
        if data.ndim == 4:
            data = np.transpose(data, (3, 2, 0, 1))
        elif data.ndim == 3:
            data = np.transpose(data, (2, 0, 1))
        else:
            raise ValueError(f"Expected 3D or 4D NIfTI data, got {data.shape}.")
        return data.astype(np.int16 if is_mask else np.float32)

    @staticmethod
    def _center_crop_or_pad(volume, target_shape):
        if volume.ndim != 3:
            raise ValueError(f"Expected 3D volume, got {volume.shape}.")
        d, h, w = volume.shape
        td, th, tw = target_shape
        pad_d, pad_h, pad_w = max(0, td-d), max(0, th-h), max(0, tw-w)
        if pad_d or pad_h or pad_w:
            volume = np.pad(
                volume,
                ((pad_d//2, pad_d-pad_d//2), (pad_h//2, pad_h-pad_h//2), (pad_w//2, pad_w-pad_w//2)),
                mode="constant",
                constant_values=0,
            )
        d, h, w = volume.shape
        start = ((max(0, d-td))//2, (max(0, h-th))//2, (max(0, w-tw))//2)
        out = volume[start[0]:start[0]+td, start[1]:start[1]+th, start[2]:start[2]+tw]
        if out.shape != target_shape:
            raise RuntimeError(f"Expected {target_shape}, got {out.shape}.")
        return np.ascontiguousarray(out)

    def _preprocess(self, volume, is_mask=False):
        if not is_mask:
            volume = volume.astype(np.float32, copy=False)
            vmin = float(volume.min())
            vmax = float(volume.max())
            if vmax - vmin > 1e-8:
                volume = (volume - vmin) / (vmax - vmin)
            else:
                volume = np.zeros_like(volume, dtype=np.float32)
        volume = self._center_crop_or_pad(volume, self.target_shape)
        if is_mask:
            tensor = torch.from_numpy(volume.astype(np.int64, copy=False)).long()
        else:
            tensor = torch.from_numpy(volume.astype(np.float32, copy=False)).float()
        return tensor.unsqueeze(0)

    def _circular_window_indices(self, center_idx, num_frames):
        if num_frames <= 0:
            raise ValueError("num_frames must be positive.")
        center_idx = int(center_idx) % num_frames
        return [
            (center_idx + offset) % num_frames
            for offset in range(-self.half_win, self.half_win + 1)
        ]

    @staticmethod
    def _read_metadata(patient_dir):
        info_path = os.path.join(patient_dir, "Info.cfg")
        if not os.path.exists(info_path):
            raise FileNotFoundError(info_path)
        metadata = {}
        with open(info_path, "r", encoding="utf-8") as f:
            for line in f:
                if ":" in line:
                    key, value = line.split(":", 1)
                    metadata[key.strip().upper()] = value.strip()
        if "ED" not in metadata or "ES" not in metadata:
            raise KeyError(f"ED/ES missing in {info_path}.")
        return {"ED": int(metadata["ED"]), "ES": int(metadata["ES"])}

    def _load_gt(self, patient_dir, frame_number):
        pattern = os.path.join(patient_dir, f"*_frame{frame_number:02d}_gt.nii*")
        files = sorted(glob.glob(pattern))
        if not files:
            return None
        return self._preprocess(self._load_nifti(files[0], is_mask=True), is_mask=True)

    def __getitem__(self, idx):
        patient_dir = self.patient_list[idx]
        patient_id = os.path.basename(patient_dir)
        metadata = self._read_metadata(patient_dir)
        ed_idx = metadata["ED"] - 1
        es_idx = metadata["ES"] - 1

        cine_files = sorted(glob.glob(os.path.join(patient_dir, "*4d.nii*")))
        if not cine_files:
            raise FileNotFoundError(f"No 4D cine volume found in {patient_dir}.")
        cine = self._load_nifti(cine_files[0], is_mask=False)
        num_frames = cine.shape[0]

        if not 0 <= ed_idx < num_frames or not 0 <= es_idx < num_frames:
            raise IndexError(f"ED/ES index out of range for {patient_id}.")

        fixed_center_idx = ed_idx
        shift = 0
        if self.mode == "train" and self.use_jitter and self.jitter_range > 0:
            shift = int(np.random.randint(-self.jitter_range, self.jitter_range + 1))
        moving_center_idx = (es_idx + shift) % num_frames

        fixed_t_idxs = self._circular_window_indices(fixed_center_idx, num_frames)
        moving_t_idxs = self._circular_window_indices(moving_center_idx, num_frames)
        unique_indices = sorted(set(fixed_t_idxs + moving_t_idxs))
        processed = {i: self._preprocess(cine[i]) for i in unique_indices}

        fixed_seq = torch.stack([processed[i] for i in fixed_t_idxs], dim=0)
        moving_seq = torch.stack([processed[i] for i in moving_t_idxs], dim=0)

        return {
            "fixed_seq": fixed_seq,
            "moving_seq": moving_seq,
            "fixed": fixed_seq[self.half_win].contiguous(),
            "moving": moving_seq[self.half_win].contiguous(),
            "fixed_gt": self._load_gt(patient_dir, metadata["ED"]),
            "moving_gt": self._load_gt(patient_dir, metadata["ES"]),
            "p_id": patient_id,
            "ed_idx": ed_idx,
            "es_idx": es_idx,
            "fixed_center_idx": fixed_center_idx,
            "moving_center_idx": moving_center_idx,
            "jitter_shift": shift,
            "fixed_t_idxs": torch.tensor(fixed_t_idxs, dtype=torch.long),
            "moving_t_idxs": torch.tensor(moving_t_idxs, dtype=torch.long),
        }
