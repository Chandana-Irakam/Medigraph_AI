"""Quantitative Grad-CAM check for the paper: lung-focus ratio on the test set + gallery."""
from __future__ import annotations
import os
import numpy as np
import pandas as pd
import torch
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .dataset import CXRDataset
from .gradcam import LungGradCAM, lung_focus_ratio, restrict_to_lungs, overlay, cam_to_full
from .model import load_checkpoint
from .calibrate import fit_temperature  # noqa
from .imaging import to_tensor_input
from .utils import load_json, save_json


def evaluate_focus_and_gallery(run_dir, df, cache_dir, device, per_class=4, max_eval=400, log=print, seed=0):
    out = os.path.join(run_dir, "eval"); os.makedirs(out, exist_ok=True)
    model, cfg, _ = load_checkpoint(os.path.join(run_dir, "best.pt"), device)
    cal = load_json(os.path.join(run_dir, "calibration.json"))
    T = np.array(cal["temperature"])
    cam = LungGradCAM(model, device)
    test = df[(df.split == "test") & (df.seg_ok if "seg_ok" in df else True)].reset_index(drop=True)
    ds = CXRDataset(test, cache_dir, cfg, False)
    mm_full = np.load(os.path.join(cache_dir, "full.npy"), mmap_mode="r")
    mm_lung = np.load(os.path.join(cache_dir, "lung.npy"), mmap_mode="r")
    # Lung mask in the coordinates of the network input (lung-crop view or whole image). Full-image runs used to be
    # scored against an all-ones mask, which gives 1.0 by construction; a missing mask is now an error.
    mask_file = "mlung.npy" if cfg.lung_mode == "lung_masked" else "mfull.npy"
    if not os.path.exists(os.path.join(cache_dir, mask_file)):
        raise FileNotFoundError(f"{mask_file} missing in {cache_dir}: rebuild the cache with the current cache.py")
    mm_mask = np.load(os.path.join(cache_dir, mask_file), mmap_mode="r")
    rng = np.random.RandomState(seed)
    ratios = {c: [] for c in cfg.classes if c != "Normal"}
    baseline = {c: [] for c in ratios}      # ratio a spatially uniform heat map would get on the same images
    gallery = {c: [] for c in ratios}
    idxs = rng.permutation(len(test))[:max_eval]
    for i in idxs:
        x, y, m, _ = ds[i]
        with torch.no_grad():
            p = 1 / (1 + np.exp(-model(x[None].to(device)).float().cpu().numpy()[0] / T))
        j = int(test.cache_idx.iloc[i])
        mask = cv2.resize(np.asarray(mm_mask[j]).astype(np.float32) / 255, (cfg.img_size, cfg.img_size))
        for k, c in enumerate(cfg.classes):
            if c == "Normal" or p[k] < cfg.candidate_threshold:
                continue
            raw = cam.raw_cams(x[None], [k])[k]
            ratios[c].append(lung_focus_ratio(raw, mask))
            baseline[c].append(lung_focus_ratio(np.ones_like(raw), mask))
            if len(gallery[c]) < per_class and y[k] == 1:
                view = np.asarray(mm_lung[j] if cfg.lung_mode == "lung_masked" else mm_full[j])
                cin = cv2.resize(restrict_to_lungs(raw, mask), (view.shape[1], view.shape[0]))
                gallery[c].append((overlay(view, cin), view, float(p[k])))
    summ = {c: dict(n=len(v), mean_lung_focus=float(np.mean(v)) if v else None,
                    p05=float(np.percentile(v, 5)) if v else None,
                    uniform_baseline=float(np.mean(baseline[c])) if v else None, view=cfg.lung_mode)
            for c, v in ratios.items()}
    save_json(summ, os.path.join(out, "gradcam_lung_focus.json"))
    log("[gradcam] lung-focus ratio (raw CAM energy inside lungs): " + str({c: (round(s['mean_lung_focus'], 3) if s['mean_lung_focus'] else None) for c, s in summ.items()}))
    cols = per_class
    fig, ax = plt.subplots(len(gallery), cols, figsize=(3 * cols, 3 * len(gallery)))
    ax = np.atleast_2d(ax)
    for r, (c, items) in enumerate(gallery.items()):
        for q in range(cols):
            a = ax[r, q]; a.axis("off")
            if q < len(items):
                a.imshow(items[q][0]); a.set_title(f"{c}  p={items[q][2]:.2f}", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(out, "gradcam_gallery.png"), dpi=200); plt.close(fig)
    return summ
