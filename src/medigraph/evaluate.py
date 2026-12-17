"""Full evaluation: calibration on VAL, thresholds on VAL, everything reported on TEST (and external hold-out)."""
from __future__ import annotations
import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve

from .dataset import CXRDataset
from .train import predict_loader
from .model import load_checkpoint
from .calibrate import fit_temperature
from .metrics import (sigmoid, per_class_auroc, per_class_auprc, find_thresholds, threshold_metrics,
                      hamming_and_subset, bootstrap_auroc_ci, expected_calibration_error, global_four_class)
from .utils import save_json, load_json


def _predict_split(model, df, cache_dir, cfg, device):
    # same image population for EVERY lung_mode, so the full-image ablation is scored on exactly the images
    # the lung-masked model is scored on (lung-QC failures are dropped in both)
    d = df[df.seg_ok] if "seg_ok" in df else df
    dl = DataLoader(CXRDataset(d, cache_dir, cfg, False), batch_size=cfg.batch_size * 2, num_workers=cfg.num_workers)
    z, y, m, i = predict_loader(model, dl, device, cfg.amp)
    return d.reset_index(drop=True), z, y, m


def plot_learning_curves(hist: pd.DataFrame, path):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].plot(hist.epoch, hist.train_loss, label="train (aug)"); ax[0].plot(hist.epoch, hist.val_loss, label="val")
    ax[0].set_title("Loss"); ax[0].legend()
    ax[1].plot(hist.epoch, hist.train_auroc, label="train (clean subset)"); ax[1].plot(hist.epoch, hist.val_auroc, label="val")
    ax[1].set_title("Mean AUROC"); ax[1].legend()
    ax[2].plot(hist.epoch, hist.gap, c="C3"); ax[2].axhline(0.03, ls="--", c="gray"); ax[2].set_title("Train - Val AUROC gap")
    for a in ax:
        a.set_xlabel("epoch"); a.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def plot_curves(y, p, m, classes, out_dir, tag):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    for k, c in enumerate(classes):
        s = m[:, k] == 1
        if s.sum() == 0 or y[s, k].sum() in (0, s.sum()):
            continue
        fpr, tpr, _ = roc_curve(y[s, k], p[s, k]); ax[0].plot(fpr, tpr, label=f"{c}")
        pr, rc, _ = precision_recall_curve(y[s, k], p[s, k]); ax[1].plot(rc, pr, label=f"{c}")
    ax[0].plot([0, 1], [0, 1], "k--", lw=.5); ax[0].set_title(f"ROC ({tag})"); ax[0].set_xlabel("FPR"); ax[0].set_ylabel("TPR")
    ax[1].set_title(f"Precision-Recall ({tag})"); ax[1].set_xlabel("Recall"); ax[1].set_ylabel("Precision")
    for a in ax:
        a.legend(); a.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, f"roc_pr_{tag}.png"), dpi=200); plt.close(fig)


def plot_reliability(y, p_raw, p_cal, m, out_dir, tag, bins=10):
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    for p, name in [(p_raw, "uncalibrated"), (p_cal, "temperature-scaled")]:
        s = m.reshape(-1) == 1
        conf, lab = p.reshape(-1)[s], y.reshape(-1)[s]
        edges = np.linspace(0, 1, bins + 1); xs, ys = [], []
        for a, b in zip(edges[:-1], edges[1:]):
            sel = (conf > a) & (conf <= b)
            if sel.sum() >= 5:
                xs.append(conf[sel].mean()); ys.append(lab[sel].mean())
        ax.plot(xs, ys, "o-", label=name)
    ax.plot([0, 1], [0, 1], "k--", lw=.5); ax.set_xlabel("confidence"); ax.set_ylabel("observed frequency")
    ax.set_title(f"Reliability ({tag})"); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, f"reliability_{tag}.png"), dpi=200); plt.close(fig)


def plot_confusion(cm, classes, path, title):
    cm = np.array(cm); n = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(5, 4.5)); im = ax.imshow(n, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes))); ax.set_xticklabels(classes, rotation=30); ax.set_yticks(range(len(classes))); ax.set_yticklabels(classes)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{cm[i, j]}\n{n[i, j]:.2f}", ha="center", va="center", fontsize=8, color="white" if n[i, j] > .5 else "black")
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def save_predictions(d, z, T, classes, path):
    """Per-image calibrated probabilities (lets the COVID-19 safeguard / report audit run later without a GPU)."""
    keep = [c for c in ["id", "path", "source", "patient", "split", "primary", "seg_ok", "lung_area", "finding_raw", "symptoms"]
            if c in d.columns]
    out = d[keep].copy()
    for k, c in enumerate(classes):
        out[f"label_{c}"] = d[f"label_{c}"].values
        out[f"mask_{c}"] = d[f"mask_{c}"].values
        out[f"logit_{c}"] = z[:, k]
        out[f"prob_{c}"] = sigmoid(z[:, k] / T[k])
    out.to_csv(path, index=False)
    return out


def _block(d, z, y, m, T, th, cl, n_boot):
    p_raw, p = sigmoid(z), sigmoid(z / T[None])
    auc, ap = per_class_auroc(y, p, m), per_class_auprc(y, p, m)
    lo, hi = bootstrap_auroc_ci(y, p, m, n_boot)
    ham, subset = hamming_and_subset(y, p, m, th)
    g4 = global_four_class(y, p, cl)
    nan2none = lambda v: None if not np.isfinite(v) else float(v)
    return dict(n=int(len(d)), auroc={c: nan2none(a) for c, a in zip(cl, auc)},
                auroc_ci95={c: [nan2none(a), nan2none(b)] for c, a, b in zip(cl, lo, hi)},
                auprc={c: nan2none(a) for c, a in zip(cl, ap)}, per_class=threshold_metrics(y, p, m, th, cl),
                hamming_loss=ham, subset_accuracy=subset,
                mean_auroc=nan2none(np.nanmean(auc)) if np.isfinite(auc).any() else None,
                ece_raw=expected_calibration_error(y, p_raw, m), ece_calibrated=expected_calibration_error(y, p, m),
                global_4class=g4 if g4["n"] else None,
                seg_ok_rate=float(d["seg_ok"].mean()) if "seg_ok" in d else None)


def evaluate_external(run_dir, ext_df, ext_cache, device, log=print, n_boot=1000, tag="ext"):
    """Evaluate a trained run on external-only test sets (own cache), using the run's VALIDATION calibration.
    All images are scored (segmentation failures fall back to the whole image exactly as the app does);
    the lung-QC-passing subset is reported as well. Writes eval/external_metrics.json + predictions_<tag>.csv."""
    out = os.path.join(run_dir, "eval"); os.makedirs(out, exist_ok=True)
    model, cfg, _ = load_checkpoint(os.path.join(run_dir, "best.pt"), device)
    cl = cfg.classes
    cal = load_json(os.path.join(run_dir, "calibration.json"))
    T, th = np.array(cal["temperature"]), np.array(cal["thresholds"])
    d = ext_df.reset_index(drop=True)
    dl = DataLoader(CXRDataset(d, ext_cache, cfg, False), batch_size=cfg.batch_size * 2, num_workers=cfg.num_workers)
    z, y, m, _ = predict_loader(model, dl, device, cfg.amp)
    save_predictions(d, z, T, cl, os.path.join(out, f"predictions_{tag}.csv"))
    rep = {}
    for src, sub in d.groupby("source"):
        ix = sub.index.values
        rep[src] = _block(sub, z[ix], y[ix], m[ix], T, th, cl, n_boot)
        if "seg_ok" in sub and sub.seg_ok.any() and not sub.seg_ok.all():
            ok = ix[sub.seg_ok.values]
            rep[src]["seg_ok_only"] = _block(d.iloc[ok], z[ok], y[ok], m[ok], T, th, cl, n_boot)
        a = rep[src]["auroc"]
        log(f"[external:{src}] n={len(ix)}  AUROC " + "  ".join(f"{c} {v:.3f}" for c, v in a.items() if v is not None)
            + f"  | ECE {rep[src]['ece_calibrated']:.3f} | lung-QC ok {rep[src]['seg_ok_rate']}")
    save_json(rep, os.path.join(out, "external_metrics.json"))
    return rep


def full_report(run_dir, df, cache_dir, device, log=print, n_boot=1000):
    """Reads <run_dir>/best.pt ; writes calibration.json, metrics.json, tables and figures to <run_dir>/eval."""
    out = os.path.join(run_dir, "eval"); os.makedirs(out, exist_ok=True)
    model, cfg, _ = load_checkpoint(os.path.join(run_dir, "best.pt"), device)
    cl = cfg.classes

    # ---- 1. calibration + thresholds from VALIDATION only
    dv, zv, yv, mv = _predict_split(model, df[df.split == "val"], cache_dir, cfg, device)
    T = fit_temperature(zv, yv, mv)
    pv = sigmoid(zv / T[None])
    th = find_thresholds(yv, pv, mv)
    save_json({"temperature": T.tolist(), "thresholds": th.tolist(), "classes": cl}, os.path.join(run_dir, "calibration.json"))
    log(f"[eval] temperature {np.round(T, 3)}   val-tuned thresholds {np.round(th, 2)}")

    report = {"classes": cl, "temperature": T.tolist(), "thresholds": th.tolist()}
    tables = []
    for tag in ["test"] + (["external"] if (df.split == "external").any() else []):
        d, z, y, m = _predict_split(model, df[df.split == tag], cache_dir, cfg, device)
        p_raw, p = sigmoid(z), sigmoid(z / T[None])
        auc, ap = per_class_auroc(y, p, m), per_class_auprc(y, p, m)
        lo, hi = bootstrap_auroc_ci(y, p, m, n_boot)
        tm = threshold_metrics(y, p, m, th, cl)
        ham, subset = hamming_and_subset(y, p, m, th)
        g4 = global_four_class(y, p, cl)
        r = dict(n=len(d), auroc={c: float(a) for c, a in zip(cl, auc)},
                 auroc_ci95={c: [float(a), float(b)] for c, a, b in zip(cl, lo, hi)},
                 auprc={c: float(a) for c, a in zip(cl, ap)}, per_class=tm, hamming_loss=ham, subset_accuracy=subset,
                 mean_auroc=float(np.nanmean(auc)), ece_raw=expected_calibration_error(y, p_raw, m),
                 ece_calibrated=expected_calibration_error(y, p, m), global_4class=g4, per_source={})
        for src, sub in d.groupby("source"):
            ix = sub.index.values
            a = per_class_auroc(y[ix], p[ix], m[ix])
            gs = global_four_class(y[ix], p[ix], cl)
            r["per_source"][src] = dict(n=len(ix), auroc={c: (None if np.isnan(v) else float(v)) for c, v in zip(cl, a)},
                                        accuracy=gs["accuracy"], macro_f1=gs["macro_f1"])
        report[tag] = r
        save_predictions(d, z, T, cl, os.path.join(out, f"predictions_{tag}.csv"))
        plot_curves(y, p, m, cl, out, tag); plot_reliability(y, p_raw, p, m, out, tag)
        plot_confusion(g4["confusion"], cl, os.path.join(out, f"confusion_{tag}.png"), f"4-class confusion ({tag})")
        for k, c in enumerate(cl):
            tables.append(dict(split=tag, cls=c, AUROC=auc[k], CI_lo=lo[k], CI_hi=hi[k], AUPRC=ap[k], **tm[c]))
        log(f"[eval:{tag}] mean AUROC {r['mean_auroc']:.4f} | 4-class acc {g4['accuracy']:.4f} macro-F1 {g4['macro_f1']:.4f} "
            f"| Hamming {ham:.4f} | ECE {r['ece_raw']:.4f}->{r['ece_calibrated']:.4f}")
    tab = pd.DataFrame(tables).round(4)
    tab.to_csv(os.path.join(out, "results_table.csv"), index=False)
    with open(os.path.join(out, "results_table.tex"), "w") as f:
        f.write(tab.to_latex(index=False, float_format="%.3f"))
    hp = os.path.join(run_dir, "history.csv")
    if os.path.exists(hp):
        plot_learning_curves(pd.read_csv(hp), os.path.join(out, "learning_curves.png"))
    save_json(report, os.path.join(out, "metrics.json"))
    return report, tab
