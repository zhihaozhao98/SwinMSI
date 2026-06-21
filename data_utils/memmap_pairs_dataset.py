import random
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from config import (
    MSI_ZERO_MASK_THRESHOLD,
    ENABLE_AUGMENTATION,
    AUGMENTATION_FLIP,
    AUGMENTATION_ROTATION,
    AUGMENTATION_INTENSITY,
    AUGMENTATION_PROB,
    NORM_HEADROOM_SCALE,
    CHANNEL_SQRT_HIGH_CLIP,
    DATASET_NOISE_FLOOR,
)

def _to_numpy(a):
    if isinstance(a, np.ndarray):
        return a
    if torch.is_tensor(a):
        return a.detach().cpu().numpy()
    return np.asarray(a)

class MemmapPairsDataset(Dataset):
    """Lightweight, multiprocessing-friendly dataset.

    Holds only the lr/hr memmap metadata (filename, dtype, shape) and lazily opens
    the file handles inside each worker process.
    """
    def __init__(
        self,
        lr_meta,
        hr_meta,
        indices,
        downsample_factor: int,
        lr_pad_multiple: int = 16,
        enable_augmentation: bool = False,
        norm_strategy: str = "channel_sqrt",
    ):
        self.lr_meta = lr_meta  # (filename, dtype, shape)
        self.hr_meta = hr_meta  # (filename, dtype, shape)
        self.indices = np.asarray(indices, dtype=np.int64)
        self.downsample_factor = int(downsample_factor)
        self.lr_pad_multiple = int(lr_pad_multiple)
        self.enable_augmentation = bool(enable_augmentation)
        self.norm_strategy = str(norm_strategy)

        self._lr_mm = None
        self._hr_mm = None

    def _get_mm(self, meta, cache_attr):
        mm = getattr(self, cache_attr)
        if mm is None:
            fname, dtype, shape = meta
            mm = np.memmap(fname, dtype=dtype, mode='r', shape=shape)
            setattr(self, cache_attr, mm)
        return mm

    def __getitem__(self, i):
        real_idx = int(self.indices[i])

        lr_mm = self._get_mm(self.lr_meta, "_lr_mm")
        hr_mm = self._get_mm(self.hr_meta, "_hr_mm")

        lr = _to_numpy(lr_mm[real_idx])
        hr = _to_numpy(hr_mm[real_idx])

        # expect 2D (H, W)
        if lr.ndim != 2 or hr.ndim != 2:
            lr = np.squeeze(lr)
            hr = np.squeeze(hr)

        if self.enable_augmentation and ENABLE_AUGMENTATION:
            lr, hr = self._augment_pair(lr, hr)

        lr_t = torch.from_numpy(lr.astype(np.float32)).unsqueeze(0)
        hr_t = torch.from_numpy(hr.astype(np.float32)).unsqueeze(0)

        lr_t = self._pad_to_multiple(lr_t, self.lr_pad_multiple)
        lr_h, lr_w = lr_t.shape[-2:]
        target_hr_h = lr_h * self.downsample_factor
        target_hr_w = lr_w * self.downsample_factor

        h_hr, w_hr = hr_t.shape[-2:]
        if h_hr > target_hr_h or w_hr > target_hr_w:
            top = max(0, (h_hr - target_hr_h) // 2)
            left = max(0, (w_hr - target_hr_w) // 2)
            hr_t = hr_t[..., top:top + target_hr_h, left:left + target_hr_w]
            h_hr, w_hr = hr_t.shape[-2:]

        pad_h = target_hr_h - h_hr
        pad_w = target_hr_w - w_hr
        if pad_h > 0 or pad_w > 0:
            hr_t = F.pad(hr_t, (0, pad_w, 0, pad_h))

        if self.norm_strategy == "channel_sqrt":
            lr_t, hr_t = self._channel_sqrt_norm(lr_t, hr_t)

        return {"lr": lr_t, "hr": hr_t, "meta": {"real_idx": real_idx}}

    def __len__(self):
        return int(self.indices.shape[0])

    @staticmethod
    def _augment_pair(lr, hr):
        # lr/hr: numpy 2D
        if AUGMENTATION_FLIP:
            if random.random() < 0.5:
                lr = np.flip(lr, axis=1)
                hr = np.flip(hr, axis=1)
            if random.random() < 0.5:
                lr = np.flip(lr, axis=0)
                hr = np.flip(hr, axis=0)

        if AUGMENTATION_ROTATION:
            k = random.randint(0, 3)
            if k:
                lr = np.rot90(lr, k)
                hr = np.rot90(hr, k)

        if AUGMENTATION_INTENSITY and random.random() < AUGMENTATION_PROB:
            alpha = random.uniform(0.5, 1.5)
            lr = lr * alpha
            hr = hr * alpha

        return np.ascontiguousarray(lr), np.ascontiguousarray(hr)

    @staticmethod
    def _pad_to_multiple(t: torch.Tensor, multiple: int) -> torch.Tensor:
        h, w = t.shape[-2:]
        pad_h = (multiple - h % multiple) % multiple
        pad_w = (multiple - w % multiple) % multiple
        if pad_h == 0 and pad_w == 0:
            return t
        return F.pad(t, (0, pad_w, 0, pad_h))

    @staticmethod
    def _channel_sqrt_norm(lr_t: torch.Tensor, hr_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # lr_t/hr_t: [1,H,W] float32
        eps = 1e-8
        clip_pct = float(CHANNEL_SQRT_HIGH_CLIP)
        noise_floor = float(DATASET_NOISE_FLOOR)

        lr_out = torch.full_like(lr_t, -1.0)
        hr_out = torch.full_like(hr_t, -1.0)

        lr_c = lr_t[0]
        hr_c = hr_t[0]

        mask_lr = lr_c > float(MSI_ZERO_MASK_THRESHOLD)
        mask_hr = hr_c > float(MSI_ZERO_MASK_THRESHOLD)

        # LR max
        if mask_lr.any():
            vals = lr_c[mask_lr]
            q = min(clip_pct, 99.99) / 100.0
            local_max_lr = float(torch.quantile(vals.flatten(), q).item()) if vals.numel() > 10 else float(vals.max().item())
        else:
            local_max_lr = 0.0

        # HR max
        if mask_hr.any():
            vals = hr_c[mask_hr]
            q = min(clip_pct, 99.99) / 100.0
            local_max_hr = float(torch.quantile(vals.flatten(), q).item()) if vals.numel() > 10 else float(vals.max().item())
        else:
            local_max_hr = 0.0

        # use a shared scale for LR and HR so the LR->HR magnitude mapping is preserved
        if local_max_lr <= 0.0 and local_max_hr <= 0.0:
            shared_max_val = 1.0
        else:
            shared_max_val = max(local_max_lr, local_max_hr, noise_floor)

        sqrt_shared_max = float(np.sqrt(shared_max_val))

        lr_norm = (torch.sqrt(torch.clamp(lr_c, min=0.0)) / (sqrt_shared_max + eps)) * float(NORM_HEADROOM_SCALE)
        hr_norm = (torch.sqrt(torch.clamp(hr_c, min=0.0)) / (sqrt_shared_max + eps)) * float(NORM_HEADROOM_SCALE)

        if mask_lr.any():
            lr_out[0][mask_lr] = torch.clamp(lr_norm[mask_lr] * 2.0 - 1.0, -1.0, 1.0)
        hr_out[0] = torch.clamp(hr_norm * 2.0 - 1.0, -1.0, 1.0)

        return lr_out, hr_out