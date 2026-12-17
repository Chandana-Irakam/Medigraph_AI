"""Evidence re-checks for numbers the paper states but whose original logs were not kept (2026-12 audit).

1. dedup_audit   : re-runs discovery + Normal caps + duplicate removal exactly as for the paper split, reports
                   images before / after, near-duplicate pairs, and checks that the re-derived kept set IS the paper
                   split. Every near-duplicate pair also gets an independent thumbnail correlation (the paper's
                   ">= 0.98" claim had no code behind it).
2. gradcam_recheck: lung-focus ratio of several trained runs on the SAME test images with the fixed gradcam_eval
                   (full-image runs are scored against the whole-image lung mask, with a uniform-map baseline).
"""
from __future__ import annotations
import os
import numpy as np
import pandas as pd
import cv2

from . import data_harmonise as dh


def _tail(p, k=3):
    return "/".join(str(p).replace("\\", "/").split("/")[-k:])


def thumb(path, size=64):
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if g is None:
        return None
    h, w = g.shape
    g = g[int(.04 * h):int(.96 * h), int(.04 * w):int(.96 * w)]          # same border crop as the dHash
    g = cv2.resize(g, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
    return (g - g.mean()) / (g.std() + 1e-6)


def pair_correlation(pa, pb, size=64):
    a, b = thumb(pa, size), thumb(pb, size)
    return float(np.nan) if a is None or b is None else float((a * b).mean())


def dedup_audit(roots, cfg, split_df, out_dir, log=print, hash_cache=None, montage_n=12):
    os.makedirs(out_dir, exist_ok=True)
    df0 = dh.discover_and_cap(roots, cfg, log)
    pairs = []
    df1 = dh.assign_groups(df0, cfg.dedup_hamming, log=log, cache_path=hash_cache, pairs_out=pairs)
    P = pd.DataFrame(pairs, columns=["i", "j", "hamming", "labels_consistent"])
    P[["i", "j"]] = np.sort(P[["i", "j"]].values, axis=1)
    P = P.drop_duplicates(["i", "j"]).reset_index(drop=True)            # a pair can share several hash segments
    kept = set(zip(df1.source, df1.path.map(_tail)))
    P["path_i"], P["path_j"] = df0.path.values[P.i], df0.path.values[P.j]
    P["source_i"], P["source_j"] = df0.source.values[P.i], df0.source.values[P.j]
    P["one_copy_dropped"] = [((si, _tail(a)) in kept) != ((sj, _tail(b)) in kept)
                             for si, a, sj, b in zip(P.source_i, P.path_i, P.source_j, P.path_j)]
    log(f"[evidence] computing thumbnail correlation for {len(P)} near-duplicate pairs")
    P["thumb_corr"] = [pair_correlation(a, b) for a, b in zip(P.path_i, P.path_j)]
    P.to_csv(os.path.join(out_dir, "near_duplicate_pairs.csv"), index=False)

    paper = set(zip(split_df.source, split_df.path.map(_tail)))
    cons = P[P.labels_consistent]
    r = cons.thumb_corr.dropna()
    summ = dict(
        images_before_dedup=int(len(df0)), images_after_dedup=int(len(df1)),
        images_removed=int(len(df0) - len(df1)),
        near_duplicate_pairs=int(len(P)), pairs_labels_consistent=int(len(cons)),
        pairs_labels_conflicting=int((~P.labels_consistent).sum()),
        pairs_cross_source=int((P.source_i != P.source_j).sum()),
        consistent_pairs_corr_min=float(r.min()) if len(r) else None,
        consistent_pairs_corr_p01=float(r.quantile(0.01)) if len(r) else None,
        consistent_pairs_corr_median=float(r.median()) if len(r) else None,
        consistent_pairs_share_corr_ge_098=float((r >= 0.98).mean()) if len(r) else None,
        consistent_pairs_n_corr_lt_090=int((r < 0.90).sum()),
        rederived_equals_paper_split=bool(kept == paper),
        rederived_only=int(len(kept - paper)), paper_split_only=int(len(paper - kept)),
        by_source_removed=(df0.source.value_counts() - df1.source.value_counts()).fillna(0).astype(int).to_dict(),
    )
    _montage(cons.sort_values("thumb_corr").head(montage_n), os.path.join(out_dir, "lowest_correlation_pairs.png"))
    return summ, P


def _montage(rows, path, size=160):
    if not len(rows):
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(len(rows), 2, figsize=(4, 2 * len(rows)))
    ax = np.atleast_2d(ax)
    for k, (_, r) in enumerate(rows.iterrows()):
        for q, p in enumerate([r.path_i, r.path_j]):
            g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            ax[k, q].imshow(cv2.resize(g, (size, size)) if g is not None else np.zeros((size, size)), cmap="gray")
            ax[k, q].axis("off")
        ax[k, 0].set_title(f"r={r.thumb_corr:.3f}  d={r.hamming}", fontsize=7, loc="left")
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def gradcam_recheck(run_dirs: dict, test_meta, cache_dir, device, log=print, max_eval=400, seed=0):
    """run_dirs: name -> folder with best.pt + calibration.json. All runs see the same sampled test images."""
    from .gradcam_eval import evaluate_focus_and_gallery
    out = {}
    for name, d in run_dirs.items():
        log(f"[evidence] Grad-CAM lung focus: {name}")
        out[name] = evaluate_focus_and_gallery(d, test_meta, cache_dir, device, max_eval=max_eval, log=log, seed=seed)
    return out
