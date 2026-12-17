from __future__ import annotations
import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, WeightedRandomSampler

from .imaging import IMAGENET_MEAN, IMAGENET_STD


class CXRDataset(Dataset):
    """Reads the cached uint8 arrays. `train=True` applies on-the-fly augmentation."""

    def __init__(self, df, cache_dir, cfg, train: bool):
        self.df, self.cfg, self.train = df.reset_index(drop=True), cfg, train
        self.cache_dir = cache_dir
        self.fname = "lung.npy" if cfg.lung_mode == "lung_masked" else "full.npy"
        self.idx = self.df["cache_idx"].values
        self.Y = self.df[[f"label_{c}" for c in cfg.classes]].values.astype(np.float32)
        self.M = self.df[[f"mask_{c}" for c in cfg.classes]].values.astype(np.float32)
        self._img = self._msk = None

    def __len__(self):
        return len(self.df)

    def _open(self):
        self._img = np.load(os.path.join(self.cache_dir, self.fname), mmap_mode="r")
        self._msk = np.load(os.path.join(self.cache_dir, "mlung.npy"), mmap_mode="r")

    def __getitem__(self, i):
        if self._img is None:
            self._open()
        j = self.idx[i]
        img = np.asarray(self._img[j]).astype(np.float32) / 255.0
        sup = np.asarray(self._msk[j]).astype(np.float32) / 255.0 if self.cfg.lung_mode == "lung_masked" else None
        img = self._augment(img, sup) if self.train else self._resize(img, sup)
        x = np.stack([img] * 3, 0)
        x = (x - IMAGENET_MEAN[:, None, None]) / IMAGENET_STD[:, None, None]
        return torch.from_numpy(x.astype(np.float32)), torch.from_numpy(self.Y[i]), torch.from_numpy(self.M[i]), i

    # ---- eval: deterministic resize, no crop (never cut away lung)
    def _resize(self, img, sup):
        s = self.cfg.img_size
        return cv2.resize(img, (s, s), interpolation=cv2.INTER_AREA)

    # ---- train: geometry + photometric aug that preserves "outside lungs == 0"
    def _augment(self, img, sup):
        s, S = self.cfg.img_size, img.shape[0]
        ang = np.random.uniform(-10, 10)
        sc = np.random.uniform(0.92, 1.08) * s / S
        tx, ty = np.random.uniform(-0.04, 0.04, 2) * s
        M = cv2.getRotationMatrix2D((S / 2, S / 2), ang, sc)
        M[:, 2] += (s / 2 - S / 2 + tx, s / 2 - S / 2 + ty)   # re-centre in the s x s output
        out = cv2.warpAffine(img, M, (s, s), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        if sup is not None:
            sp = cv2.warpAffine(sup, M, (s, s), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        if np.random.rand() < 0.5:
            out = out[:, ::-1]
            if sup is not None:
                sp = sp[:, ::-1]
        if np.random.rand() < 0.5:
            out = np.clip(out, 0, 1) ** np.random.uniform(0.8, 1.25)
        out = out * np.random.uniform(0.85, 1.15) + np.random.uniform(-0.06, 0.06)
        if np.random.rand() < 0.3:
            out = out + np.random.normal(0, np.random.uniform(0.005, 0.03), out.shape)
        if np.random.rand() < 0.15:
            out = cv2.GaussianBlur(np.ascontiguousarray(out, dtype=np.float32), (0, 0), np.random.uniform(0.4, 1.0))
        if np.random.rand() < 0.2:      # small cut-out (<= 12 % of side), regularises without erasing whole lesions
            h = int(s * np.random.uniform(0.05, 0.12))
            y0, x0 = np.random.randint(0, s - h, 2)
            out = np.array(out)
            out[y0:y0 + h, x0:x0 + h] = 0
        out = np.clip(out, 0, 1)
        if sup is not None:
            out = out * np.clip(sp, 0, 1)          # background stays exactly 0
        return np.ascontiguousarray(out, dtype=np.float32)


def make_sampler(df, cfg):
    """sqrt(1/freq) over (source, primary-class) cells, capped at `sampler_cap`x (PPT slide 11).
    Cells (not only classes) are used so a single dataset cannot dominate a class."""
    cell = (df["source"] + "|" + df["primary"]).values
    vc = pd_value_counts(cell)
    w = np.array([1.0 / np.sqrt(vc[c]) for c in cell])
    w = np.minimum(w / w.min(), cfg.sampler_cap)
    return WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), num_samples=len(df), replacement=True)


def pd_value_counts(arr):
    u, c = np.unique(arr, return_counts=True)
    return dict(zip(u, c))
