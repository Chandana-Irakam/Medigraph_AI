from __future__ import annotations
from dataclasses import asdict
import glob, hashlib, os, shutil
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

# name -> (constructor, ImageNet weights enum, feature channels)
BACKBONES = {
    "densenet121": ("densenet121", "DenseNet121_Weights", 1024),          # proposed (PPT)
    "convnext_tiny": ("convnext_tiny", "ConvNeXt_Tiny_Weights", 768),     # backbone ablation
    "efficientnet_v2_s": ("efficientnet_v2_s", "EfficientNet_V2_S_Weights", 1280),  # backbone ablation
}


class PretrainedWeightsError(RuntimeError):
    """Raised instead of silently training from random weights (the cause of the invalid follow-up runs)."""


def weight_file_name(backbone):
    """torchvision file name of the ImageNet weights, e.g. convnext_tiny-983f1562.pth (8 hex = SHA-256 prefix)."""
    return os.path.basename(getattr(torchvision.models, BACKBONES[backbone][1]).IMAGENET1K_V1.url)


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def stage_local_weights(backbone, weights_dir=""):
    """Find the torchvision ImageNet file below `weights_dir` (e.g. a Kaggle input dataset) and copy it into the
    torch hub cache so torchvision loads it without any download. Returns the cached path or None."""
    fname = weight_file_name(backbone)
    dst = os.path.join(torch.hub.get_dir(), "checkpoints", fname)
    if not os.path.exists(dst) and weights_dir:
        hits = glob.glob(os.path.join(weights_dir, "**", fname), recursive=True)
        if hits:
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy(hits[0], dst)
    return dst if os.path.exists(dst) else None


def init_signature(model):
    """Numbers that tell pretrained from random init after the fact (see docs/09). ConvNeXt LayerScale starts at
    1e-6 when random and is O(0.1-1) when ImageNet-pretrained."""
    sd = model.state_dict()
    ls = [v.abs().flatten() for k, v in sd.items() if k.endswith("layer_scale")]
    first = next(v for k, v in sd.items() if v.ndim == 4)
    out = {"first_conv_abs_mean": float(first.abs().mean())}
    if ls:
        ls = torch.cat(ls)
        out.update(layer_scale_max=float(ls.max()), layer_scale_median=float(ls.median()))
    return out


class MediGraphNet(nn.Module):
    """Backbone (ImageNet) -> GAP -> Dropout -> Linear(C, 4).  Four independent sigmoid outputs.

    `features` is the last convolutional block and is the Grad-CAM layer for every backbone, so the training
    loop, Grad-CAM and inference code are backbone-agnostic.

    pretrained=True NEVER falls back to random init: if the ImageNet weights cannot be loaded (no local file
    under `weights_dir`, no internet, hash mismatch) a PretrainedWeightsError is raised. `self.init_info`
    records where the initial weights came from."""

    def __init__(self, n_classes=4, dropout=0.4, pretrained=True, backbone="densenet121", weights_dir=""):
        super().__init__()
        if backbone not in BACKBONES:
            raise KeyError(f"unknown backbone {backbone}; choose from {list(BACKBONES)}")
        ctor, wname, dim = BACKBONES[backbone]
        self.backbone = backbone
        if pretrained:
            w = getattr(torchvision.models, wname).IMAGENET1K_V1
            local = stage_local_weights(backbone, weights_dir)
            try:
                base = getattr(torchvision.models, ctor)(weights=w)
            except Exception as e:
                raise PretrainedWeightsError(
                    f"ImageNet weights for {backbone} could not be loaded ({type(e).__name__}: {e}). Attach "
                    f"{weight_file_name(backbone)} as a Kaggle input and set WEIGHTS_DIR, or turn Internet ON. "
                    "Training from random init is refused.") from e
            path = local or os.path.join(torch.hub.get_dir(), "checkpoints", weight_file_name(backbone))
            digest = sha256_file(path)
            prefix = weight_file_name(backbone).rsplit("-", 1)[-1].split(".")[0]
            if not digest.startswith(prefix):
                raise PretrainedWeightsError(f"{path}: SHA-256 {digest[:8]} does not match torchvision's {prefix}")
            self.init_info = {"init": "imagenet", "weights_file": os.path.basename(path), "sha256": digest}
        else:
            base = getattr(torchvision.models, ctor)(weights=None)
            self.init_info = {"init": "random"}
        self.features = base.features
        # ConvNeXt normalises pooled features with a LayerNorm in its own classifier: keep it (pretrained)
        self.post = base.classifier[0] if backbone.startswith("convnext") else nn.Identity()
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(dim, n_classes)

    def forward(self, x, return_feat=False):
        f = self.features(x)                                   # (B,C,h,w)  <- Grad-CAM layer
        if self.backbone.startswith("densenet"):
            f = F.relu(f, inplace=False)                       # DenseNet's own forward applies ReLU after norm5
        g = self.post(F.adaptive_avg_pool2d(f, 1)).flatten(1)
        z = self.fc(self.drop(g))
        return (z, f) if return_feat else z

    def head_parameters(self):
        return list(self.post.parameters()) + list(self.fc.parameters())


class ModelEMA:
    """Exponential moving average of weights (and BN buffers). Evaluated instead of raw weights."""

    def __init__(self, model, decay=0.998):
        import copy
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = decay

    @torch.no_grad()
    def update(self, model):
        for e, m in zip(self.ema.state_dict().values(), model.state_dict().values()):
            if e.dtype.is_floating_point:
                e.mul_(self.decay).add_(m.detach(), alpha=1 - self.decay)
            else:
                e.copy_(m)


def save_checkpoint(path, model, cfg, extra=None):
    torch.save({"model": model.state_dict(), "cfg": asdict(cfg), "extra": extra or {}}, path)


def load_checkpoint(path, device="cpu"):
    from .config import Config
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = Config()
    for k, v in ck["cfg"].items():
        if hasattr(cfg, k):
            setattr(cfg, k, tuple(v) if k == "split" else v)
    model = MediGraphNet(len(cfg.classes), cfg.dropout, pretrained=False, backbone=getattr(cfg, "backbone", "densenet121"))
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), cfg, ck.get("extra", {})
