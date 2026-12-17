"""Pre-compute and cache every image once (CLAHE + lung segmentation + lung crop) as uint8 .npy memmaps.

Why: training then reads raw arrays (no JPEG decode / no CLAHE / no U-Net per epoch) -> T4 stays busy.
Files written to out_dir:  full.npy  lung.npy  mlung.npy  mfull.npy   (N,S,S) uint8      cache_meta.csv
(mlung = lung mask in lung-crop coordinates, mfull = lung mask in whole-image coordinates)
"""
from __future__ import annotations
import os
import numpy as np
import pandas as pd
import cv2
import torch
from torch.utils.data import Dataset, DataLoader

from .imaging import read_gray, canonical, make_views
from .lung_unet import predict_prob


class _Raw(Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        try:
            return torch.from_numpy(canonical(read_gray(self.paths[i]))), 1
        except Exception:
            return torch.zeros(512, 512, dtype=torch.uint8), 0


def build_cache(df: pd.DataFrame, unet, out_dir: str, cfg, device, batch=48, workers=4, log=print) -> pd.DataFrame:
    os.makedirs(out_dir, exist_ok=True)
    N, S = len(df), cfg.cache_size
    mk = lambda n: np.lib.format.open_memmap(os.path.join(out_dir, n), mode="w+", dtype=np.uint8, shape=(N, S, S))
    full, lung, mlung, mfull = mk("full.npy"), mk("lung.npy"), mk("mlung.npy"), mk("mfull.npy")
    area, ok, rd = np.zeros(N, np.float32), np.zeros(N, bool), np.zeros(N, bool)
    loader = DataLoader(_Raw(df["path"].tolist()), batch_size=batch, num_workers=workers)
    i = 0
    for xb, rb in loader:
        c512 = xb.numpy()
        c256 = np.stack([cv2.resize(c, (256, 256), interpolation=cv2.INTER_AREA) for c in c512])
        prob = predict_prob(unet, c256, device)
        for k in range(len(c512)):
            v = make_views(c512[k], prob[k], cfg)
            full[i], lung[i] = v["full"], v["lung"]
            mlung[i] = (np.clip(v["m_lung"], 0, 1) * 255).astype(np.uint8)
            mfull[i] = (np.clip(v["m_full"], 0, 1) * 255).astype(np.uint8)
            area[i], ok[i], rd[i] = v["area"], v["ok"], bool(rb[k])
            i += 1
        if (i // batch) % 40 == 0:
            log(f"[cache] {i}/{N}")
    full.flush(); lung.flush(); mlung.flush(); mfull.flush()
    out = df.copy()
    out["cache_idx"] = np.arange(N)
    out["lung_area"], out["seg_ok"], out["read_ok"] = area, ok, rd
    out.to_csv(os.path.join(out_dir, "cache_meta.csv"), index=False)
    return out


def qc_report(df: pd.DataFrame) -> pd.DataFrame:
    """Segmentation QC rate per source. If a source has > ~5 % failures add masks for that domain."""
    g = df.groupby("source").agg(n=("id", "count"), seg_ok_rate=("seg_ok", "mean"),
                                 read_ok_rate=("read_ok", "mean"), mean_lung_area=("lung_area", "mean"))
    return g.round(3)
