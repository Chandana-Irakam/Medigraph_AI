"""Two-stage training with every anti-over/under-fitting device switched on.

Stage A  (warmup_epochs): backbone frozen, only the new head learns         -> no destruction of ImageNet features
Stage B  (<= epochs)    : discriminative LR (backbone << head), cosine decay, EMA weights, grad-clip
Regularisation          : dropout, weight decay, label smoothing, augmentation, optional mixup, class/source-balanced sampler
Model selection         : EMA weights, best validation MEAN AUROC, early stopping (patience, min_delta)
Honest diagnostics      : train metrics are computed on an un-augmented TRAIN SUBSET each epoch so the
                          train-vs-val gap is apples-to-apples  ->  diagnose_fit()
"""
from __future__ import annotations
import os, time, math, json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .dataset import CXRDataset, make_sampler
from .losses import MaskedFocalLoss
from .metrics import mean_auroc, per_class_auroc
from .model import MediGraphNet, ModelEMA, save_checkpoint, init_signature, PretrainedWeightsError
from .utils import seed_everything, save_json


@torch.no_grad()
def predict_loader(model, loader, device, amp=True):
    model.eval()
    Z, Y, M, I = [], [], [], []
    for x, y, m, i in loader:
        with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
            z = model(x.to(device, non_blocking=True))
        Z.append(z.float().cpu()); Y.append(y); M.append(m); I.append(i)
    return (torch.cat(Z).numpy(), torch.cat(Y).numpy(), torch.cat(M).numpy(), torch.cat(I).numpy())


def _mixup(x, y, m, alpha):
    lam = float(np.random.beta(alpha, alpha))
    perm = torch.randperm(x.size(0), device=x.device)
    return lam * x + (1 - lam) * x[perm], lam * y + (1 - lam) * y[perm], m * m[perm]


def fit(cfg, df, cache_dir, out_dir, device, log=print, resume=True, max_train_batches=None):
    seed_everything(cfg.seed)
    os.makedirs(out_dir, exist_ok=True)
    cfg.to_json(os.path.join(out_dir, "config.json"))
    tr, va = df[df.split == "train"], df[df.split == "val"]
    if "seg_ok" in df:                    # every lung_mode trains on the same images (controlled ablation)
        tr, va = tr[tr.seg_ok], va[va.seg_ok]
    if len(tr) == 0 or len(va) == 0:
        raise RuntimeError("Empty train/val set after filtering. If lung_mode='lung_masked', every image may have failed the "
                           "segmentation QC: inspect qc_report(df) and the mask contact sheet, retrain the U-Net, or lower lung_min_area.")
    log(f"[fit] train {len(tr)}  val {len(va)}  backbone={cfg.backbone}  mode={cfg.lung_mode}  loss={cfg.loss_mode}")

    dl_kw = dict(num_workers=cfg.num_workers, pin_memory=device.type == "cuda", persistent_workers=cfg.num_workers > 0)
    train_ds = CXRDataset(tr, cache_dir, cfg, train=True)
    tl = DataLoader(train_ds, batch_size=cfg.batch_size, sampler=make_sampler(tr, cfg), drop_last=True, **dl_kw)
    vl = DataLoader(CXRDataset(va, cache_dir, cfg, False), batch_size=cfg.batch_size * 2, **dl_kw)
    sub = tr.sample(min(3000, len(tr)), random_state=cfg.seed)
    sl = DataLoader(CXRDataset(sub, cache_dir, cfg, False), batch_size=cfg.batch_size * 2, **dl_kw)

    model = MediGraphNet(len(cfg.classes), cfg.dropout, cfg.pretrained, cfg.backbone,
                         weights_dir=getattr(cfg, "weights_dir", "")).to(device).to(memory_format=torch.channels_last)
    init_info = dict(model.init_info, **{"at_init_" + k: v for k, v in init_signature(model).items()})
    if cfg.pretrained and init_info.get("init") != "imagenet":
        raise PretrainedWeightsError(f"pretrained=True but init is {init_info}")
    init_p = os.path.join(out_dir, "init.json")
    if os.path.exists(init_p):                     # resuming: the earlier part of this run must have the same init
        prev = json.load(open(init_p))
        if prev.get("init") != init_info["init"] or prev.get("sha256") != init_info.get("sha256"):
            raise PretrainedWeightsError(f"{out_dir} was started with init {prev}, now {init_info}: delete the folder")
    elif os.path.exists(os.path.join(out_dir, "last.pt")):
        raise PretrainedWeightsError(f"{out_dir}/last.pt has no init.json (made by the old code): delete the folder")
    save_json(init_info, init_p)
    log(f"[fit] init: {init_info}")
    ema = ModelEMA(model, cfg.ema_decay)
    crit = MaskedFocalLoss(cfg.loss_mode, cfg.focal_gamma, cfg.focal_alpha, cfg.label_smoothing)
    scaler = torch.cuda.amp.GradScaler(enabled=cfg.amp and device.type == "cuda")

    head_params = model.head_parameters()
    opt = torch.optim.AdamW([{"params": model.features.parameters(), "lr": cfg.lr_backbone},
                             {"params": head_params, "lr": cfg.lr_head}], weight_decay=cfg.weight_decay)
    steps_per_epoch = len(tl) if max_train_batches is None else min(len(tl), max_train_batches)
    total_B = cfg.epochs * steps_per_epoch
    warm = min(300, total_B // 10)
    base_lrs = [cfg.lr_backbone, cfg.lr_head]

    def set_lr(step_B):
        f = (step_B + 1) / warm if step_B < warm else 0.5 * (1 + math.cos(math.pi * (step_B - warm) / max(total_B - warm, 1)))
        f = max(f, 0.01)
        for g, b in zip(opt.param_groups, base_lrs):
            g["lr"] = b * f

    hist, best, bad, start_ep = [], -1.0, 0, 0
    last_p = os.path.join(out_dir, "last.pt")
    if resume and os.path.exists(last_p):
        ck = torch.load(last_p, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); ema.ema.load_state_dict(ck["ema"]); opt.load_state_dict(ck["opt"])
        hist, best, bad, start_ep = ck["hist"], ck["best"], ck["bad"], ck["epoch"]
        log(f"[fit] resumed from epoch {start_ep}")

    n_epochs = cfg.warmup_epochs + cfg.epochs
    for ep in range(start_ep, n_epochs):
        stageA = ep < cfg.warmup_epochs
        for p in model.features.parameters():
            p.requires_grad_(not stageA)
        model.train()
        if stageA:
            model.features.eval()                  # keep BN statistics fixed while the head warms up
        t0, run, nb = time.time(), 0.0, 0
        for b, (x, y, m, _) in enumerate(tl):
            if max_train_batches is not None and b >= max_train_batches:
                break
            x = x.to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
            y, m = y.to(device), m.to(device)
            if cfg.mixup_alpha > 0 and not stageA:
                x, y, m = _mixup(x, y, m, cfg.mixup_alpha)
            if not stageA:
                set_lr(max(ep - cfg.warmup_epochs, 0) * steps_per_epoch + b)
            else:
                opt.param_groups[0]["lr"] = 0.0          # backbone frozen
                opt.param_groups[1]["lr"] = cfg.lr_head
            with torch.autocast(device_type=device.type, enabled=cfg.amp and device.type == "cuda"):
                loss = crit(model(x), y, m)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(opt); scaler.update()
            ema.update(model)
            run += loss.item(); nb += 1
        ev = ema.ema if not stageA else model
        zv, yv, mv, _ = predict_loader(ev, vl, device, cfg.amp)
        zt, yt, mt, _ = predict_loader(ev, sl, device, cfg.amp)
        with torch.no_grad():
            v_loss = float(crit(torch.as_tensor(zv), torch.as_tensor(yv), torch.as_tensor(mv)))
        v_auc, t_auc = mean_auroc(yv, 1 / (1 + np.exp(-zv)), mv), mean_auroc(yt, 1 / (1 + np.exp(-zt)), mt)
        rec = dict(epoch=ep + 1, stage="A" if stageA else "B", train_loss=run / max(nb, 1), val_loss=v_loss,
                   train_auroc=t_auc, val_auroc=v_auc, gap=t_auc - v_auc,
                   lr_backbone=opt.param_groups[0]["lr"], secs=time.time() - t0)
        rec.update({f"val_auc_{c}": float(a) for c, a in zip(cfg.classes, per_class_auroc(yv, 1 / (1 + np.exp(-zv)), mv))})
        hist.append(rec)
        log(f"[ep {ep + 1:02d}/{n_epochs} {rec['stage']}] loss {rec['train_loss']:.4f}  val_loss {v_loss:.4f}  "
            f"AUROC train {t_auc:.4f} val {v_auc:.4f} gap {rec['gap']:+.4f}  ({rec['secs']:.0f}s)")
        if not stageA:
            if v_auc > best + cfg.min_delta:
                best, bad = v_auc, 0
                save_checkpoint(os.path.join(out_dir, "best.pt"), ev, cfg, {"val_auroc": v_auc, "epoch": ep + 1, "init": init_info})
                log(f"        ** new best val AUROC {best:.4f} (saved)")
            else:
                bad += 1
        torch.save({"model": model.state_dict(), "ema": ema.ema.state_dict(), "opt": opt.state_dict(),
                    "hist": hist, "best": best, "bad": bad, "epoch": ep + 1}, last_p)
        pd.DataFrame(hist).to_csv(os.path.join(out_dir, "history.csv"), index=False)
        if not stageA and bad >= cfg.patience:
            log(f"[fit] early stopping: no val improvement for {cfg.patience} epochs")
            break
    verdict = diagnose_fit(pd.DataFrame(hist))
    save_json(verdict, os.path.join(out_dir, "fit_diagnosis.json"))
    log("[fit] diagnosis: " + verdict["verdict"] + " -- " + verdict["advice"])
    return pd.DataFrame(hist), verdict


def diagnose_fit(h: pd.DataFrame) -> dict:
    """Heuristic over/under-fit verdict from the learning curves (stage B only)."""
    b = h[h.stage == "B"].reset_index(drop=True)
    if len(b) < 3:
        bi = int(b.val_auroc.idxmax()) if len(b) else None
        return dict(verdict="INCONCLUSIVE", advice="train longer",
                    best_epoch=int(b.epoch.iloc[bi]) if bi is not None else None,
                    best_val_auroc=float(b.val_auroc.max()) if len(b) else None,
                    gap_at_best=float(b.gap.iloc[bi]) if bi is not None else None, val_loss_rising=False)
    best_i = int(b.val_auroc.idxmax())
    gap_best = float(b.gap.iloc[best_i])
    tail = b.iloc[-3:]
    val_loss_rising = bool(tail.val_loss.is_monotonic_increasing and tail.val_loss.iloc[-1] > b.val_loss.min() * 1.05)
    still_improving = bool(b.val_auroc.iloc[-3:].is_monotonic_increasing and best_i >= len(b) - 3)
    if b.val_auroc.max() < 0.90 and still_improving:
        v, a = "UNDERFIT", "Train longer or use preset 'high_capacity' (img 256, lower weight decay, higher backbone LR)."
    elif b.val_auroc.max() < 0.90:
        v, a = "UNDERFIT", "Both curves plateau low: check labels/segmentation QC, use preset 'high_capacity'."
    elif gap_best > 0.03 and val_loss_rising:
        v, a = "OVERFIT", "Use preset 'strong_reg' (dropout 0.5, wd 5e-4, mixup 0.2, lower backbone LR) or add data."
    elif gap_best > 0.03:
        v, a = "MILD_OVERFIT", "Gap > 0.03 at the best epoch; acceptable if val AUROC is high. Consider 'strong_reg'."
    else:
        v, a = "GOOD_FIT", "Train/val gap <= 0.03 at the best epoch and no sign of divergence: keep best.pt."
    return dict(verdict=v, advice=a, best_epoch=int(b.epoch.iloc[best_i]), best_val_auroc=float(b.val_auroc.max()),
                gap_at_best=gap_best, val_loss_rising=val_loss_rising)
