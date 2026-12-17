"""Mask-aware metrics. A class is only scored on images where its label is KNOWN (mask == 1)."""
from __future__ import annotations
import numpy as np
from sklearn.metrics import (roc_auc_score, average_precision_score, confusion_matrix,
                             precision_recall_fscore_support)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def per_class_auroc(y, p, m):
    out = []
    for k in range(y.shape[1]):
        s = m[:, k] == 1
        yy = y[s, k]
        out.append(roc_auc_score(yy, p[s, k]) if s.sum() > 0 and 0 < yy.sum() < len(yy) else np.nan)
    return np.array(out)


def mean_auroc(y, p, m):
    a = per_class_auroc(y, p, m)
    return float(np.nanmean(a)) if np.isfinite(a).any() else 0.0


def per_class_auprc(y, p, m):
    out = []
    for k in range(y.shape[1]):
        s = m[:, k] == 1
        yy = y[s, k]
        out.append(average_precision_score(yy, p[s, k]) if s.sum() and 0 < yy.sum() < len(yy) else np.nan)
    return np.array(out)


def find_thresholds(y, p, m, grid=np.arange(0.05, 0.96, 0.01)):
    """Per-class threshold that maximises F1 on VALIDATION data (never on test)."""
    th = []
    for k in range(y.shape[1]):
        s = m[:, k] == 1
        best, bt = -1, 0.5
        for t in grid:
            pr = p[s, k] >= t
            tp = (pr & (y[s, k] == 1)).sum(); fp = (pr & (y[s, k] == 0)).sum(); fn = (~pr & (y[s, k] == 1)).sum()
            f1 = 2 * tp / max(2 * tp + fp + fn, 1)
            if f1 > best:
                best, bt = f1, t
        th.append(float(bt))
    return np.array(th)


def threshold_metrics(y, p, m, th, classes):
    rows = {}
    for k, c in enumerate(classes):
        s = m[:, k] == 1
        pr, yy = (p[s, k] >= th[k]).astype(int), y[s, k].astype(int)
        tp = int(((pr == 1) & (yy == 1)).sum()); tn = int(((pr == 0) & (yy == 0)).sum())
        fp = int(((pr == 1) & (yy == 0)).sum()); fn = int(((pr == 0) & (yy == 1)).sum())
        rows[c] = dict(threshold=float(th[k]), n_known=int(s.sum()), n_pos=int(yy.sum()),
                       precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1),
                       specificity=tn / max(tn + fp, 1), f1=2 * tp / max(2 * tp + fp + fn, 1),
                       accuracy=(tp + tn) / max(len(yy), 1))
    return rows


def hamming_and_subset(y, p, m, th):
    pred = (p >= th[None]).astype(int)
    wrong = ((pred != y) * m).sum()
    hamming = wrong / max(m.sum(), 1)
    ok_rows = (((pred != y) * m).sum(1) == 0)
    return float(hamming), float(ok_rows.mean())


def bootstrap_auroc_ci(y, p, m, n=1000, seed=0):
    rng = np.random.RandomState(seed)
    N, K = y.shape
    res = np.full((n, K), np.nan)
    for b in range(n):
        i = rng.randint(0, N, N)
        res[b] = per_class_auroc(y[i], p[i], m[i])
    lo, hi = np.nanpercentile(res, [2.5, 97.5], axis=0)
    return lo, hi


def expected_calibration_error(y, p, m, bins=15):
    s = m.reshape(-1) == 1
    conf, lab = p.reshape(-1)[s], y.reshape(-1)[s]
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        sel = (conf > a) & (conf <= b)
        if sel.any():
            ece += sel.mean() * abs(conf[sel].mean() - lab[sel].mean())
    return float(ece)


def global_four_class(y, p, classes):
    """Open-set style single-label view: truth = the positive class (if exactly one), pred = argmax.
    Ignores 'other' images. Reports accuracy / macro-F1 / confusion matrix."""
    pos = y.sum(1) == 1
    gt, pr = y[pos].argmax(1), p[pos].argmax(1)
    pr_, rc_, f1_, _ = precision_recall_fscore_support(gt, pr, labels=range(len(classes)), zero_division=0)
    return dict(n=int(pos.sum()), accuracy=float((gt == pr).mean()), macro_f1=float(f1_.mean()),
                per_class_f1=dict(zip(classes, map(float, f1_))),
                confusion=confusion_matrix(gt, pr, labels=range(len(classes))).tolist())
