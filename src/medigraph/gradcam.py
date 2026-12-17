"""Grad-CAM that cannot point outside the lungs.

Three independent guarantees
  1. INPUT   : the network only ever sees lung-cropped, outside-lung-zeroed images (imaging.make_views)
  2. OUTPUT  : the CAM is multiplied by the (slightly dilated) lung mask and re-normalised INSIDE the lungs
  3. METRIC  : lung_focus_ratio = share of raw CAM energy that falls inside the lungs, reported for the paper
The CAM is then pasted back into whole-X-ray coordinates so the clinician sees it on the full radiograph.
"""
from __future__ import annotations
import cv2
import numpy as np
import torch
import torch.nn.functional as F


class LungGradCAM:
    def __init__(self, model, device):
        self.model, self.device = model.eval(), device

    def raw_cams(self, x: torch.Tensor, class_ids):
        """x (1,3,H,W) -> {k: (H,W) raw CAM in [0,1]} for every k in class_ids (one forward pass)."""
        out = {}
        with torch.enable_grad():
            z, f = self.model(x.to(self.device), return_feat=True)
            for k in class_ids:
                g = torch.autograd.grad(z[0, k], f, retain_graph=True)[0]
                w = g.mean((2, 3), keepdim=True)
                cam = F.relu((w * f).sum(1, keepdim=True))
                cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
                cam = cam.detach().cpu().numpy()
                out[k] = cam / cam.max() if cam.max() > 0 else cam
        return out


def lung_focus_ratio(cam: np.ndarray, lung_mask: np.ndarray, thr: float = 0.5) -> float:
    """Fraction of CAM energy inside the lungs (1.0 = perfectly confined)."""
    tot = float(cam.sum())
    return float((cam * (lung_mask > thr)).sum() / tot) if tot > 0 else 1.0


def restrict_to_lungs(cam: np.ndarray, lung_mask: np.ndarray) -> np.ndarray:
    """Zero the CAM outside the lungs and renormalise to [0,1] inside them."""
    c = cam * np.clip(lung_mask, 0, 1)
    c[lung_mask < 0.05] = 0.0                      # hard zero outside the (dilated) lungs
    return c / c.max() if c.max() > 0 else c


def cam_to_full(cam_lung: np.ndarray, bbox, canvas: int = 512) -> np.ndarray:
    """Paste a CAM defined on the lung-cropped view back onto the whole-radiograph canvas."""
    y0, y1, x0, x1 = bbox
    full = np.zeros((canvas, canvas), np.float32)
    full[y0:y1, x0:x1] = cv2.resize(cam_lung.astype(np.float32), (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
    return full


def overlay(gray_u8: np.ndarray, cam: np.ndarray, alpha: float = 0.5, min_show: float = 0.15) -> np.ndarray:
    """Jet heatmap over a grayscale image; pixels where cam < min_show stay un-tinted (so empty regions
    are not painted blue). Returns RGB uint8."""
    if cam.shape != gray_u8.shape:
        cam = cv2.resize(cam, (gray_u8.shape[1], gray_u8.shape[0]), interpolation=cv2.INTER_LINEAR)
    base = cv2.cvtColor(gray_u8, cv2.COLOR_GRAY2RGB).astype(np.float32)
    heat = cv2.applyColorMap((np.clip(cam, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1].astype(np.float32)
    a = (alpha * np.clip((cam - min_show) / (1 - min_show), 0, 1))[..., None]
    return np.clip(base * (1 - a) + heat * a, 0, 255).astype(np.uint8)
