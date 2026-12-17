"""Single source of truth for every hyper-parameter.

Presets
-------
balanced        default; chosen to sit between under- and over-fitting for ~40k images
strong_reg      use if the diagnosis cell says OVERFIT
high_capacity   use if the diagnosis cell says UNDERFIT
"""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
import json

CLASSES = ["Normal", "Tuberculosis", "Pneumonia", "COVID-19"]


@dataclass
class Config:
    # ---------------- data ----------------
    classes: list = field(default_factory=lambda: list(CLASSES))
    cache_size: int = 256          # stored resolution of cached images
    img_size: int = 224            # network input
    seed: int = 42
    split: tuple = (0.70, 0.15, 0.15)   # approx; realised by 7-fold / 6-fold group splitting
    holdout_source: str = ""       # e.g. "kermany" -> whole source used only as external test
    # per-source caps stop "Normal" from dominating (None = no cap)
    cap_normal: dict = field(default_factory=lambda: {"nih": 5000, "covid_radiography": 6000, "tbx11k": 3000})
    include_lung_opacity_as_pneumonia: bool = False   # COVID-19 Radiography "Lung_Opacity" is non-COVID opacity; excluded by default
    dedup_hamming: int = 10        # 256-bit dHash distance at/below which images are the same group

    # ---------------- lung restriction ----------------
    lung_mode: str = "lung_masked"   # "lung_masked" | "full"  (full = ablation)
    lung_dilate_frac: float = 0.03   # dilate lung mask by this fraction of image width (keep pleural edge)
    lung_margin_frac: float = 0.05   # margin around lung bounding box
    lung_min_area: float = 0.10      # QC: lung area fraction of image must be in [min, max]
    lung_max_area: float = 0.75
    seg_epochs: int = 6            # val Dice ~0.965 after epoch 1 on Kaggle; 6 epochs is ample
    seg_batch: int = 32
    seg_lr: float = 1e-3

    # ---------------- model ----------------
    backbone: str = "densenet121"    # densenet121 (proposed) | convnext_tiny | efficientnet_v2_s (backbone ablation)
    dropout: float = 0.4
    pretrained: bool = True
    weights_dir: str = ""            # folder searched for torchvision ImageNet .pth files (no download needed)

    # ---------------- loss ----------------
    loss_mode: str = "masked_focal"   # masked_focal | masked_bce | naive_focal (ablation)
    focal_gamma: float = 2.0
    focal_alpha: float = 0.5     # 0.5 = neutral; sampler already balances (0.25 down-weights positives)
    label_smoothing: float = 0.05

    # ---------------- optimisation ----------------
    batch_size: int = 48
    num_workers: int = 4
    warmup_epochs: int = 2           # stage A: backbone frozen, head only
    epochs: int = 30                 # stage B: full fine-tuning (upper bound)
    lr_head: float = 1e-3
    lr_backbone: float = 1e-4
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    ema_decay: float = 0.998
    mixup_alpha: float = 0.0         # >0 enables mixup (strong_reg uses 0.2)
    patience: int = 6
    min_delta: float = 1e-4
    amp: bool = True
    sampler_cap: float = 20.0

    # ---------------- inference / agent ----------------
    candidate_threshold: float = 0.30
    normal_threshold: float = 0.50

    def to_json(self, path):
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)

    @staticmethod
    def from_json(path):
        with open(path) as f:
            d = json.load(f)
        c = Config()
        for k, v in d.items():
            if hasattr(c, k):
                setattr(c, k, tuple(v) if k == "split" else v)
        return c


PRESETS = {
    "balanced": {},
    "strong_reg": dict(dropout=0.5, weight_decay=5e-4, mixup_alpha=0.2, lr_backbone=5e-5,
                       label_smoothing=0.1, ema_decay=0.999),
    "high_capacity": dict(dropout=0.3, weight_decay=1e-5, lr_backbone=2e-4, img_size=256,
                          epochs=40, patience=8, mixup_alpha=0.0),
}


def get_config(preset: str = "balanced", **overrides) -> Config:
    c = Config()
    for k, v in {**PRESETS[preset], **overrides}.items():
        if not hasattr(c, k):
            raise KeyError(f"unknown config key {k}")
        setattr(c, k, v)
    return c
