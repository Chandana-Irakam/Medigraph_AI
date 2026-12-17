"""One-stop single-image predictor used by the CLI, the agent and the Streamlit app."""
from __future__ import annotations
import os
import numpy as np
import torch

from .config import CLASSES
from .imaging import read_gray, canonical, make_views, to_tensor_input
from .lung_unet import load_unet, predict_prob
from .model import load_checkpoint
from .gradcam import LungGradCAM, lung_focus_ratio, restrict_to_lungs, cam_to_full, overlay
from .utils import load_json
import cv2


class MediGraphPredictor:
    def __init__(self, model_dir: str, unet_path: str, device=None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model, self.cfg, _ = load_checkpoint(os.path.join(model_dir, "best.pt"), self.device)
        self.unet = load_unet(unet_path, self.device)
        n = len(self.cfg.classes)
        self.T = np.ones(n)
        self.thr = np.full(n, self.cfg.candidate_threshold)
        cal = os.path.join(model_dir, "calibration.json")
        if os.path.exists(cal):
            d = load_json(cal)
            self.T = np.array(d.get("temperature", self.T))
            self.thr = np.array(d.get("thresholds", self.thr))
        self.cam = LungGradCAM(self.model, self.device)

    @torch.no_grad()
    def _views(self, gray):
        c512 = canonical(gray)
        c256 = cv2.resize(c512, (256, 256), interpolation=cv2.INTER_AREA)
        prob = predict_prob(self.unet, c256[None], self.device)[0]
        return c512, make_views(c512, prob, self.cfg)

    def predict(self, image, with_cam: bool = True, cam_threshold: float | None = None) -> dict:
        gray = image if isinstance(image, np.ndarray) else read_gray(image)
        if gray.ndim == 3:
            gray = cv2.cvtColor(gray, cv2.COLOR_RGB2GRAY)
        c512, v = self._views(gray)
        use_lung = self.cfg.lung_mode == "lung_masked"
        view = v["lung"] if use_lung else v["full"]
        mask = v["m_lung"] if use_lung else np.ones_like(v["m_full"])
        x = to_tensor_input(view, self.cfg.img_size)[None]
        with torch.no_grad():
            z = self.model(x.to(self.device)).float().cpu().numpy()[0]
        p = 1 / (1 + np.exp(-z / self.T))
        classes = self.cfg.classes
        res = dict(classes=classes, probs={c: float(p[i]) for i, c in enumerate(classes)},
                   seg_ok=bool(v["ok"]), lung_area=float(v["area"]), canvas=c512, overlays={}, lung_focus={})
        thr = cam_threshold if cam_threshold is not None else self.cfg.candidate_threshold
        cand = [i for i, c in enumerate(classes) if c != "Normal" and p[i] >= thr]
        res["candidates"] = [classes[i] for i in cand]
        if with_cam and cand:
            sz = self.cfg.img_size
            m_sz = cv2.resize(mask, (sz, sz), interpolation=cv2.INTER_AREA)
            for i, cam in self.cam.raw_cams(x, cand).items():
                res["lung_focus"][classes[i]] = lung_focus_ratio(cam, m_sz)
                cam_in = restrict_to_lungs(cam, m_sz)
                cam_in = cv2.resize(cam_in, (v["lung"].shape[1], v["lung"].shape[0]))
                if use_lung and v["ok"]:
                    full_cam = cam_to_full(cam_in, v["bbox"], 512)
                else:
                    full_cam = cv2.resize(cam_in, (512, 512))
                res["overlays"][classes[i]] = overlay(c512, full_cam)
        return res
