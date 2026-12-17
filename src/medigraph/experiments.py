"""One-session experiment queue for the paper (Kaggle 12 h commit).

Harmonisation, the lung U-Net and the image cache are built ONCE; every experiment below re-uses them and
writes its own run directory (best.pt, history.csv, fit_diagnosis.json, eval/...). Same split for every
run (only the external hold-out run re-splits), so all rows of the comparison table are directly comparable.

Fit control loop (proposed model):
    train with PRESET  ->  diagnose_fit
        OVERFIT / MILD_OVERFIT (gap > 0.03)  -> retrain with 'strong_reg'
        UNDERFIT (val AUROC < 0.90)          -> retrain with 'high_capacity'
    keep the run with the higher validation mean AUROC as the proposed model; both runs are reported.
"""
from __future__ import annotations
import os, json, time, glob, traceback
import pandas as pd

from .config import get_config
from .train import fit
from .evaluate import full_report, evaluate_external
from .gradcam_eval import evaluate_focus_and_gallery
from . import data_harmonise as dh

BASE_OVERRIDES = {}      # merged into EVERY run's config (e.g. {"num_workers": 2}); per-run overrides win
REUSE_UNVERIFIED = {}     # run name -> True to reuse a finished run made before init provenance was recorded

# settings that legitimately differ between runs or machines and are not part of the experiment
_IGNORE_IN_DIFF = {"num_workers", "weights_dir"}


def config_diff(cfg, ref=None):
    """Fields where `cfg` differs from the seed-42 reference config (default: get_config('balanced',
    backbone='convnext_tiny')). A controlled run must differ in exactly the factor it studies."""
    from dataclasses import asdict
    ref = asdict(ref or get_config("balanced", backbone="convnext_tiny"))
    return {k: v for k, v in asdict(cfg).items() if k not in _IGNORE_IN_DIFF and ref.get(k) != v
            and not (isinstance(v, (list, tuple)) and list(v) == list(ref.get(k) or []))}


def add_external(run_dir, ext_meta, ext_cache, device, n_boot=1000, log=print):
    """Evaluate a finished run on the external-only sets and merge the headline numbers into summary.json."""
    sp = os.path.join(run_dir, "summary.json")
    out = json.load(open(sp)) if os.path.exists(sp) else {}
    if ext_meta is None or not len(ext_meta):
        return out
    if os.path.exists(os.path.join(run_dir, "eval", "external_metrics.json")) and any(k.startswith("ext_") for k in out):
        return out
    rep = evaluate_external(run_dir, ext_meta, ext_cache, device, log=log, n_boot=n_boot)
    for src, r in rep.items():
        out[f"ext_{src}_n"] = r["n"]
        out[f"ext_{src}_mean_auroc"] = r["mean_auroc"]
        for c, a in r["auroc"].items():
            if a is not None:
                out[f"ext_{src}_auroc_{c}"] = a
        out[f"ext_{src}_ece_cal"] = r["ece_calibrated"]
    with open(sp, "w") as f:
        json.dump(out, f, indent=2, default=str)
    return out


def run_one(name, meta, cache_dir, runs_root, device, preset="balanced", seed=42, backbone="densenet121",
            overrides=None, holdout="", n_boot=1000, smoke=False, log=print, ext_meta=None, ext_cache=None):
    cfg = get_config(preset, seed=seed, backbone=backbone, holdout_source=holdout, **{**BASE_OVERRIDES, **(overrides or {})})
    if smoke:
        cfg.epochs, cfg.warmup_epochs = 1, 1
    run_dir = os.path.join(runs_root, name)
    if os.path.exists(os.path.join(run_dir, "summary.json")):      # finished earlier (this or a previous session) -> reuse
        prev = json.load(open(os.path.join(run_dir, "summary.json")))
        if cfg.pretrained and prev.get("init") != "imagenet" and not REUSE_UNVERIFIED.get(name):
            raise RuntimeError(f"{run_dir} has no verified ImageNet init in summary.json (old code); delete it or "
                               f"set experiments.REUSE_UNVERIFIED['{name}'] = True after checking it by hand")
        log(f"[run] {name}: already done, re-using")
        return add_external(run_dir, ext_meta, ext_cache, device, n_boot, log)
    df = meta
    if holdout:                                # re-split with this source kept out as an external test set
        df = dh.make_splits(meta.drop(columns=["split"]), cfg, log=log)
        dh.check_no_leakage(df)
    log(f"\n==================== {name}  (backbone={backbone}, preset={preset}, seed={seed}, "
        f"overrides={overrides or {}}, holdout={holdout or '-'}) ====================")
    t0 = time.time()
    hist, verdict = fit(cfg, df, cache_dir, run_dir, device, log=log)
    report, tab = full_report(run_dir, df, cache_dir, device, log=log, n_boot=n_boot)
    try:
        evaluate_focus_and_gallery(run_dir, df, cache_dir, device, per_class=4, max_eval=60 if smoke else 400, log=log)
    except Exception as e:                     # Grad-CAM failure must never kill the queue
        log(f"[gradcam] skipped: {e}")
    out = dict(run=name, backbone=backbone, preset=preset, seed=seed, overrides=json.dumps(overrides or {}),
               holdout=holdout or "", verdict=verdict["verdict"], best_epoch=verdict.get("best_epoch"),
               val_auroc=verdict.get("best_val_auroc"), gap_at_best=verdict.get("gap_at_best"),
               test_mean_auroc=report["test"]["mean_auroc"], test_acc=report["test"]["global_4class"]["accuracy"],
               test_macro_f1=report["test"]["global_4class"]["macro_f1"], test_hamming=report["test"]["hamming_loss"],
               test_ece_cal=report["test"]["ece_calibrated"], minutes=round((time.time() - t0) / 60, 1))
    for c, a in report["test"]["auroc"].items():
        out[f"auroc_{c}"] = a
    init = json.load(open(os.path.join(run_dir, "init.json")))
    out.update(init=init["init"], init_weights_file=init.get("weights_file"), init_sha256=init.get("sha256"),
               init_layer_scale_max=init.get("at_init_layer_scale_max"), n_test_evaluated=report["test"].get("n"),
               config_diff=json.dumps(config_diff(cfg)))
    if "external" in report:
        out["external_mean_auroc"] = report["external"]["mean_auroc"]
        out["external_acc"] = report["external"]["global_4class"]["accuracy"]
    if "external" in report:                   # per-source numbers of the hold-out (e.g. Shenzhen)
        for src, r in report["external"]["per_source"].items():
            for c, a in r["auroc"].items():
                if a is not None:
                    out[f"holdout_{src}_auroc_{c}"] = a
    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump(out, f, indent=2, default=str)
    return add_external(run_dir, ext_meta, ext_cache, device, n_boot, log)


def fit_controlled_proposed(meta, cache_dir, runs_root, device, preset="balanced", seed=42, backbone="densenet121",
                            n_boot=1000, smoke=False, log=print):
    """Train the proposed model; if the fit diagnosis says over/under-fit, retrain with the matching preset."""
    rows = [run_one(f"{backbone}_{preset}_seed{seed}", meta, cache_dir, runs_root, device, preset, seed, backbone,
                    n_boot=n_boot, smoke=smoke, log=log)]
    v = rows[0]["verdict"]
    fix = "strong_reg" if v in ("OVERFIT", "MILD_OVERFIT") else "high_capacity" if v == "UNDERFIT" else None
    if fix and fix != preset and not smoke:
        log(f"[fit-control] verdict {v} -> retraining with preset '{fix}'")
        rows.append(run_one(f"{backbone}_{fix}_seed{seed}", meta, cache_dir, runs_root, device, fix, seed, backbone,
                            n_boot=n_boot, smoke=smoke, log=log))
    best = max(rows, key=lambda r: (r["val_auroc"] or 0))
    log(f"[fit-control] proposed model = {best['run']} (val AUROC {best['val_auroc'] or float('nan'):.4f}, verdict {best['verdict']})")
    return best, rows


BACKBONE_CANDIDATES = ["densenet121", "convnext_tiny", "efficientnet_v2_s"]


def select_backbone(meta, cache_dir, runs_root, device, preset="balanced", seed=42, candidates=None,
                    n_boot=1000, smoke=False, log=print):
    """Train every candidate backbone with identical settings (same split, preset, seed); the winner is the one
    with the highest VALIDATION mean AUROC (test set never used for the choice). Nothing else in the
    architecture changes between candidates."""
    rows = []
    for bb in (candidates or BACKBONE_CANDIDATES):
        try:
            rows.append(run_one(f"{bb}_{preset}_seed{seed}", meta, cache_dir, runs_root, device, preset, seed, bb,
                                n_boot=n_boot, smoke=smoke, log=log))
        except Exception:
            log(f"[backbone] {bb} FAILED:\n{traceback.format_exc()}")
    if not rows:
        raise RuntimeError("every backbone failed")
    win = max(rows, key=lambda r: (r["val_auroc"] or 0))
    log("[backbone] validation mean AUROC: " + ", ".join(f"{r['backbone']} {r['val_auroc'] or float('nan'):.4f}" for r in rows))
    log(f"[backbone] selected: {win['backbone']}")
    return win["backbone"], rows


def default_queue(backbone, best_preset, seed=42):
    """(name, kwargs) for ablations / robustness / external validation of the SELECTED backbone + preset."""
    p, b = best_preset, backbone
    kw = dict(backbone=b, preset=p)
    return [
        # ablations of the selected model
        (f"abl_no_lung_{b}_{p}", dict(seed=seed, overrides={"lung_mode": "full"}, **kw)),
        (f"abl_naive_loss_{b}_{p}", dict(seed=seed, overrides={"loss_mode": "naive_focal"}, **kw)),
        (f"abl_masked_bce_{b}_{p}", dict(seed=seed, overrides={"loss_mode": "masked_bce"}, **kw)),
        # seed repeats (mean +/- std)
        (f"{b}_{p}_seed7", dict(seed=7, **kw)),
        (f"{b}_{p}_seed2025", dict(seed=2025, **kw)),
        # external validation: Shenzhen never seen in training
        (f"{b}_{p}_holdout-shenzhen", dict(seed=seed, holdout="shenzhen", **kw)),
    ]


def followup_queue(part, backbone="convnext_tiny", preset="balanced", seed=42):
    """Remaining experiments of the paper (Sec. VI), for the proposed ConvNeXt-Tiny / balanced model.
    Split into parts that each fit one 12 h Kaggle session (~105 min per training run on a T4).
      1: external validation (Shenzhen held out) + seeds 7 and 2025
      2: ablations (full image, unknown-as-negative loss, masked BCE)
      3: backbone comparison (DenseNet-121, EfficientNetV2-S) under identical settings"""
    b, p = backbone, preset
    kw = dict(backbone=b, preset=p)
    parts = {
        1: [(f"{b}_{p}_holdout-shenzhen", dict(seed=seed, holdout="shenzhen", **kw)),
            (f"{b}_{p}_seed7", dict(seed=7, **kw)),
            (f"{b}_{p}_seed2025", dict(seed=2025, **kw))],
        2: [(f"abl_no_lung_{b}_{p}", dict(seed=seed, overrides={"lung_mode": "full"}, **kw)),
            (f"abl_naive_loss_{b}_{p}", dict(seed=seed, overrides={"loss_mode": "naive_focal"}, **kw)),
            (f"abl_masked_bce_{b}_{p}", dict(seed=seed, overrides={"loss_mode": "masked_bce"}, **kw))],
        3: [(f"densenet121_{p}_seed{seed}", dict(seed=seed, backbone="densenet121", preset=p)),
            (f"efficientnet_v2_s_{p}_seed{seed}", dict(seed=seed, backbone="efficientnet_v2_s", preset=p))],
    }
    return parts[part]


def controlled_queue(part, preset="balanced"):
    """Controlled reruns after the init audit (docs/09). Every run = the seed-42 ConvNeXt-Tiny config with
    verified ImageNet init, the same split, and EXACTLY ONE changed factor (checked by `expected_diff`).
      A: training seeds 7, 2025 + Shenzhen hold-out     B: ablations     C (optional): backbone seeds"""
    b, p = "convnext_tiny", preset
    kw = dict(backbone=b, preset=p)
    parts = {
        "A": [(f"{b}_{p}_seed7", dict(seed=7, **kw)),
              (f"{b}_{p}_seed2025", dict(seed=2025, **kw)),
              (f"{b}_{p}_holdout-shenzhen", dict(seed=42, holdout="shenzhen", **kw))],
        "B": [(f"abl_no_lung_{b}_{p}", dict(seed=42, overrides={"lung_mode": "full"}, **kw)),
              (f"abl_naive_loss_{b}_{p}", dict(seed=42, overrides={"loss_mode": "naive_focal"}, **kw)),
              (f"abl_masked_bce_{b}_{p}", dict(seed=42, overrides={"loss_mode": "masked_bce"}, **kw))],
        "C": [(f"{bb}_{p}_seed{s}", dict(seed=s, backbone=bb, preset=p))
              for bb in ("densenet121", "efficientnet_v2_s") for s in (7, 2025)],
    }
    return parts[part]


def expected_diff(kw):
    """The only config fields a queued run may change relative to the seed-42 ConvNeXt reference."""
    d = dict(kw.get("overrides") or {})
    if kw.get("seed", 42) != 42:
        d["seed"] = kw["seed"]
    if kw.get("backbone", "convnext_tiny") != "convnext_tiny":
        d["backbone"] = kw["backbone"]
    if kw.get("holdout"):
        d["holdout_source"] = kw["holdout"]
    return d


def run_queue(queue, meta, cache_dir, runs_root, device, budget_hours=11.0, t_start=None, n_boot=1000,
              smoke=False, log=print, ext_meta=None, ext_cache=None, est_run_hours=0.0):
    t_start = t_start or time.time()
    rows = []
    for name, kw in queue:
        used = (time.time() - t_start) / 3600
        done = os.path.exists(os.path.join(runs_root, name, "summary.json"))
        if not done and used + est_run_hours > budget_hours:
            log(f"[queue] time budget reached ({used:.1f} h used, ~{est_run_hours:.1f} h per run) -> skipping {name} and the rest")
            break
        try:
            rows.append(run_one(name, meta, cache_dir, runs_root, device, n_boot=n_boot, smoke=smoke, log=log,
                                ext_meta=ext_meta, ext_cache=ext_cache, **kw))
        except Exception:
            log(f"[queue] {name} FAILED:\n{traceback.format_exc()}")
    return rows


def collect(runs_root) -> pd.DataFrame:
    rows = [json.load(open(p)) for p in glob.glob(os.path.join(runs_root, "*", "summary.json"))]
    return pd.DataFrame(rows).sort_values("run").reset_index(drop=True) if rows else pd.DataFrame()
