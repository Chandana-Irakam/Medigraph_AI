"""Small U-Net for lung segmentation + training/prediction helpers.

Trained on the lung masks that ship with the COVID-19 Radiography Database
(~21k image/mask pairs). Heavy brightness/contrast/scale augmentation is used so the model
transfers to the other four sources (Kermany, Shenzhen, TBX11K, NIH).
"""
from __future__ import annotations
import os, glob, time
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from .imaging import read_gray, canonical


# ------------------------------------------------------------------ model
def _block(i, o):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
        nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, base: int = 32):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8, base * 16]
        self.e1, self.e2, self.e3, self.e4, self.e5 = (_block(1, c[0]), _block(c[0], c[1]),
                                                       _block(c[1], c[2]), _block(c[2], c[3]), _block(c[3], c[4]))
        self.d4, self.d3, self.d2, self.d1 = (_block(c[4] + c[3], c[3]), _block(c[3] + c[2], c[2]),
                                              _block(c[2] + c[1], c[1]), _block(c[1] + c[0], c[0]))
        self.out = nn.Conv2d(c[0], 1, 1)

    @staticmethod
    def _up(x, ref):
        return F.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=False)

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(F.max_pool2d(e1, 2))
        e3 = self.e3(F.max_pool2d(e2, 2))
        e4 = self.e4(F.max_pool2d(e3, 2))
        e5 = self.e5(F.max_pool2d(e4, 2))
        d4 = self.d4(torch.cat([self._up(e5, e4), e4], 1))
        d3 = self.d3(torch.cat([self._up(d4, e3), e3], 1))
        d2 = self.d2(torch.cat([self._up(d3, e2), e2], 1))
        d1 = self.d1(torch.cat([self._up(d2, e1), e1], 1))
        return self.out(d1)           # logits


# ------------------------------------------------------------------ data
def find_seg_pairs(root: str, classes_skip=()):
    """Find (image, mask) pairs in the COVID-19 Radiography layout: <root>/<Class>/{images,masks}/<name>.png"""
    pairs = []
    for img_dir in glob.glob(os.path.join(root, "**", "images"), recursive=True):
        mask_dir = os.path.join(os.path.dirname(img_dir), "masks")
        if not os.path.isdir(mask_dir):
            continue
        if any(s.lower() in img_dir.lower() for s in classes_skip):
            continue
        masks = {os.path.splitext(f)[0].lower(): f for f in os.listdir(mask_dir)}
        for f in os.listdir(img_dir):
            stem = os.path.splitext(f)[0].lower()
            if stem in masks:
                pairs.append((os.path.join(img_dir, f), os.path.join(mask_dir, masks[stem])))
    return sorted(pairs)


class SegDataset(Dataset):
    def __init__(self, pairs, train: bool, size: int = 256):
        self.pairs, self.train, self.size = pairs, train, size

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        ip, mp = self.pairs[i]
        img = canonical(read_gray(ip))
        msk = read_gray(mp)
        img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_AREA)
        msk = cv2.resize(msk, (self.size, self.size), interpolation=cv2.INTER_NEAREST)
        msk = (msk > 127).astype(np.float32)
        img = img.astype(np.float32) / 255.0
        if self.train:
            img, msk = self._augment(img, msk)
        return torch.from_numpy(img[None]), torch.from_numpy(msk[None])

    def _augment(self, img, msk):
        s = self.size
        ang = np.random.uniform(-12, 12)
        sc = np.random.uniform(0.85, 1.15)
        tx, ty = np.random.uniform(-0.08, 0.08, 2) * s
        M = cv2.getRotationMatrix2D((s / 2, s / 2), ang, sc)
        M[:, 2] += (tx, ty)
        img = cv2.warpAffine(img, M, (s, s), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        msk = cv2.warpAffine(msk, M, (s, s), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
        if np.random.rand() < 0.5:
            img, msk = img[:, ::-1].copy(), msk[:, ::-1].copy()
        # domain jitter: other sources look different from the COVID-19 Radiography set
        g = np.random.uniform(0.6, 1.6)
        img = np.clip(img, 0, 1) ** g
        img = img * np.random.uniform(0.7, 1.3) + np.random.uniform(-0.15, 0.15)
        if np.random.rand() < 0.3:
            img = cv2.GaussianBlur(img, (0, 0), np.random.uniform(0.5, 1.5))
        if np.random.rand() < 0.3:
            img = img + np.random.normal(0, 0.03, img.shape)
        if np.random.rand() < 0.3:      # simulate black borders / collimation
            b = int(np.random.uniform(0.02, 0.10) * s)
            img[:, :b] = 0
            img[:, s - b:] = 0
        return np.clip(img, 0, 1).astype(np.float32), msk.astype(np.float32)


# ------------------------------------------------------------------ train / predict
def dice_loss(logits, target, eps=1.0):
    p = torch.sigmoid(logits)
    inter = (p * target).sum((1, 2, 3))
    return 1 - ((2 * inter + eps) / (p.sum((1, 2, 3)) + target.sum((1, 2, 3)) + eps)).mean()


@torch.no_grad()
def _val_dice(model, loader, device):
    model.eval()
    ds = []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        p = (torch.sigmoid(model(x)) > 0.5).float()
        inter = (p * y).sum((1, 2, 3))
        ds.append(((2 * inter + 1) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + 1)).cpu())
    return float(torch.cat(ds).mean())


def train_unet(pairs, out_path, cfg, device, workers=4, max_pairs=None, log=print):
    rng = np.random.RandomState(cfg.seed)
    idx = rng.permutation(len(pairs))
    if max_pairs:
        idx = idx[:max_pairs]
    n_val = max(8, int(0.05 * len(idx)))
    val_pairs = [pairs[i] for i in idx[:n_val]]
    tr_pairs = [pairs[i] for i in idx[n_val:]]
    tl = DataLoader(SegDataset(tr_pairs, True), batch_size=cfg.seg_batch, shuffle=True,
                    num_workers=workers, drop_last=True, pin_memory=True)
    vl = DataLoader(SegDataset(val_pairs, False), batch_size=cfg.seg_batch, num_workers=workers)
    model = UNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.seg_lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.seg_lr, total_steps=cfg.seg_epochs * len(tl))
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))
    best = -1.0
    for ep in range(cfg.seg_epochs):
        model.train()
        t0, tot = time.time(), 0.0
        for x, y in tl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                lg = model(x)
                loss = F.binary_cross_entropy_with_logits(lg.float(), y) + dice_loss(lg.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item()
        d = _val_dice(model, vl, device)
        log(f"[U-Net] epoch {ep + 1}/{cfg.seg_epochs}  loss {tot / len(tl):.4f}  val-Dice {d:.4f}  ({time.time() - t0:.0f}s)")
        if d > best:
            best = d
            torch.save({"model": model.state_dict(), "val_dice": d}, out_path)
    log(f"[U-Net] best val-Dice {best:.4f} -> {out_path}")
    return best


def load_unet(path, device):
    ck = torch.load(path, map_location=device)
    m = UNet().to(device)
    m.load_state_dict(ck["model"])
    return m.eval()


@torch.no_grad()
def predict_prob(model, canon_batch256: np.ndarray, device, tta: bool = True) -> np.ndarray:
    """canon_batch256: (B,256,256) uint8 CLAHE images -> (B,256,256) float prob."""
    x = torch.from_numpy(canon_batch256.astype(np.float32) / 255.0)[:, None].to(device)
    with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
        p = torch.sigmoid(model(x).float())
        if tta:
            p = 0.5 * (p + torch.sigmoid(model(x.flip(-1)).float()).flip(-1))
    return p[:, 0].cpu().numpy()
