"""Image pre-processing shared by training cache, evaluation and the live app.

Every consumer calls `make_views()` so train-time and inference-time pixels are identical.

Pipeline
--------
raw gray -> canonical 512 (percentile clip + CLAHE)
         -> lung probability (U-Net at 256)
         -> clean mask (2 largest blobs, holes filled)
         -> dilate slightly (keep the pleural edge), feather
         -> crop to lung bounding box (+margin), zero everything outside the lungs
Result: the classifier never sees ribs-outside-lung, shoulders, text markers, devices or
the black borders -- the source of the "detection outside the lungs" problem in the old Grad-CAM.
"""
from __future__ import annotations
import cv2
import numpy as np

CANON = 512


# ------------------------------------------------------------------ I/O
def read_gray(path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise IOError(f"cannot read image: {path}")
    if img.ndim == 3:
        img = cv2.cvtColor(img[..., :3], cv2.COLOR_BGR2GRAY)
    if img.dtype != np.uint8:                       # 16-bit PNG etc.
        img = img.astype(np.float32)
        lo, hi = np.percentile(img, [0.5, 99.5])
        img = np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1) * 255
        img = img.astype(np.uint8)
    return img


def canonical(gray: np.ndarray, clip: float = 2.0, tile: int = 8) -> np.ndarray:
    """512x512 uint8, robust intensity stretch, CLAHE(clip=2.0, 8x8) as in the PPT."""
    g = cv2.resize(gray, (CANON, CANON), interpolation=cv2.INTER_AREA)
    lo, hi = np.percentile(g, [0.5, 99.5])
    if hi - lo < 1:
        lo, hi = float(g.min()), float(g.max()) + 1
    g = np.clip((g.astype(np.float32) - lo) / (hi - lo), 0, 1)
    g = (g * 255).astype(np.uint8)
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile)).apply(g)


# ------------------------------------------------------------------ mask clean-up
def _fill_holes(m: np.ndarray) -> np.ndarray:
    h, w = m.shape
    ff = (m > 0).astype(np.uint8) * 255
    pad = cv2.copyMakeBorder(ff, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    flood = np.zeros((h + 4, w + 4), np.uint8)
    cv2.floodFill(pad, flood, (0, 0), 255)
    holes = cv2.bitwise_not(pad)[1:-1, 1:-1]
    return ((ff | holes) > 0).astype(np.uint8)


def clean_mask(prob: np.ndarray, thr: float = 0.5) -> np.ndarray:
    """prob (H,W) in [0,1] -> binary uint8 mask with at most the two largest blobs, holes filled."""
    m = (prob >= thr).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return np.zeros_like(m)
    areas = stats[1:, cv2.CC_STAT_AREA]
    order = np.argsort(-areas)
    keep = [order[0] + 1]
    if len(order) > 1 and areas[order[1]] >= 0.15 * areas[order[0]]:
        keep.append(order[1] + 1)
    out = np.isin(lab, keep).astype(np.uint8)
    return _fill_holes(out)


# ------------------------------------------------------------------ views
def make_views(canon512: np.ndarray, prob256: np.ndarray, cfg) -> dict:
    """Build every view the pipeline needs from one canonical image and its lung probability map.

    Returns dict with
      full      (S,S) uint8  whole CLAHE image                          (ablation input)
      lung      (S,S) uint8  lung-cropped, outside-lung zeroed           (main input)
      m_full    (S,S) float  dilated lung mask in whole-image coords
      m_lung    (S,S) float  dilated lung mask in cropped-view coords    (used to clip Grad-CAM)
      bbox      (y0,y1,x0,x1) on the 512 canvas
      area      lung-area fraction, ok (QC bool)
    """
    S = cfg.cache_size
    m256 = clean_mask(prob256)
    area = float(m256.mean())
    ok = bool(m256.sum() > 0) and cfg.lung_min_area <= area <= cfg.lung_max_area
    full = cv2.resize(canon512, (S, S), interpolation=cv2.INTER_AREA)

    if not ok:                                   # fall back to the whole image, flagged
        ones = np.ones((S, S), np.float32)
        return dict(full=full, lung=full.copy(), m_full=ones, m_lung=ones,
                    bbox=(0, CANON, 0, CANON), area=area, ok=False)

    m512 = cv2.resize(m256, (CANON, CANON), interpolation=cv2.INTER_NEAREST)
    k = max(3, int(cfg.lung_dilate_frac * CANON)) | 1
    m_d = cv2.dilate(m512, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    soft = cv2.GaussianBlur(m_d.astype(np.float32), (0, 0), 3.0)
    ys, xs = np.where(m_d > 0)
    mg = int(cfg.lung_margin_frac * CANON)
    y0, y1 = max(0, ys.min() - mg), min(CANON, ys.max() + 1 + mg)
    x0, x1 = max(0, xs.min() - mg), min(CANON, xs.max() + 1 + mg)

    crop = (canon512[y0:y1, x0:x1].astype(np.float32) * soft[y0:y1, x0:x1])
    lung = cv2.resize(crop.astype(np.uint8), (S, S), interpolation=cv2.INTER_AREA)
    m_lung = cv2.resize(soft[y0:y1, x0:x1], (S, S), interpolation=cv2.INTER_AREA)
    m_full = cv2.resize(soft, (S, S), interpolation=cv2.INTER_AREA)
    return dict(full=full, lung=lung, m_full=m_full, m_lung=m_lung,
                bbox=(int(y0), int(y1), int(x0), int(x1)), area=area, ok=True)


# ------------------------------------------------------------------ network tensor
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)


def to_tensor_input(gray_uint8: np.ndarray, size: int):
    """(S,S) uint8 -> torch (3,size,size) ImageNet-normalised."""
    import torch
    g = cv2.resize(gray_uint8, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    x = np.stack([g, g, g], 0)
    x = (x - IMAGENET_MEAN[:, None, None]) / IMAGENET_STD[:, None, None]
    return torch.from_numpy(x)
