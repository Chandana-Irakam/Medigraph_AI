"""Collects every finished run (one or more Kaggle bundles) into the tables Sec. V/VI of the paper needs:
seeds (mean +/- std), ablations (delta vs proposed), backbones, external validation and the COVID-19 safeguard."""
from __future__ import annotations
import glob, json, os, shutil, zipfile
import numpy as np
import pandas as pd

CLASSES = ["Normal", "Tuberculosis", "Pneumonia", "COVID-19"]
PROPOSED = dict(backbone="convnext_tiny", preset="balanced")
METRICS = ["test_mean_auroc"] + [f"auroc_{c}" for c in CLASSES] + ["test_acc", "test_macro_f1", "test_hamming", "test_ece_cal"]


def _unpack(paths, tmp):
    dirs = []
    for p in paths:
        if p.lower().endswith(".zip"):
            d = os.path.join(tmp, os.path.splitext(os.path.basename(p))[0])
            if not os.path.isdir(d):
                with zipfile.ZipFile(p) as z:
                    z.extractall(d)
            dirs.append(d)
        else:
            dirs.append(p)
    return dirs


def find_runs(dirs):
    """{run_name: run_dir}; when a run appears in several bundles, keep the copy with the richest summary."""
    runs = {}
    for d in dirs:
        for sp in glob.glob(os.path.join(d, "**", "summary.json"), recursive=True):
            rd = os.path.dirname(sp)
            s = json.load(open(sp))
            name = s.get("run", os.path.basename(rd))
            if name not in runs or len(s) > len(json.load(open(os.path.join(runs[name], "summary.json")))):
                runs[name] = rd
    return runs


def _ms(x):
    x = pd.to_numeric(x, errors="coerce").dropna()
    if not len(x):
        return ""
    return f"{x.mean():.3f} ± {x.std(ddof=1):.3f}" if len(x) > 1 else f"{x.mean():.3f}"


def _tex(df, path):
    with open(path, "w", encoding="utf-8") as f:
        f.write(df.to_latex(index=False, float_format="%.3f").replace("±", r"$\pm$"))


def build(paths, out_dir, tmp=None, log=print):
    os.makedirs(out_dir, exist_ok=True)
    tmp = tmp or os.path.join(out_dir, "_unpacked")
    runs = find_runs(_unpack(paths, tmp))
    if not runs:
        raise RuntimeError("no summary.json found in the given bundles")
    rows = [json.load(open(os.path.join(d, "summary.json"))) for d in runs.values()]
    allr = pd.DataFrame(rows).sort_values("run").reset_index(drop=True)
    for c in ("overrides", "holdout"):
        allr[c] = allr.get(c, "").fillna("").astype(str)
    allr["overrides"] = allr.overrides.replace("", "{}")
    allr.round(4).to_csv(os.path.join(out_dir, "all_runs.csv"), index=False)
    log(f"[tables] {len(allr)} runs: {', '.join(allr.run)}")
    out = {"all_runs": allr}

    is_prop = (allr.backbone == PROPOSED["backbone"]) & (allr.preset == PROPOSED["preset"])
    plain = is_prop & (allr.overrides == "{}") & (allr.holdout == "")
    ext_cols = [c for c in allr.columns if c.startswith("ext_") and c.endswith("_mean_auroc")]

    # ---- seeds
    seeds = allr[plain].sort_values("seed")
    if len(seeds):
        cols = [c for c in METRICS + ext_cols if c in seeds]
        t = seeds[["seed"] + cols].copy().astype(object).reset_index(drop=True)
        t.loc[len(t)] = ["mean ± std"] + [_ms(seeds[c]) for c in cols]
        t.to_csv(os.path.join(out_dir, "seeds.csv"), index=False); _tex(t.astype(str), os.path.join(out_dir, "seeds.tex"))
        out["seeds"] = t

    # ---- ablations (vs proposed seed 42)
    base = allr[plain & (allr.seed == 42)]
    abl = allr[allr.run.str.startswith("abl_")]
    if len(base) and len(abl):
        b = base.iloc[0]
        cols = [c for c in METRICS + ext_cols if c in allr]
        recs = [dict(variant="proposed (lung mask, masked focal)", **{c: b[c] for c in cols})]
        for _, r in abl.iterrows():
            ov = json.loads(r.overrides) if r.overrides else {}
            lab = "full image (no lung mask)" if ov.get("lung_mode") == "full" else \
                  "unknown labels as negative" if ov.get("loss_mode") == "naive_focal" else \
                  "masked BCE instead of focal" if ov.get("loss_mode") == "masked_bce" else r.run
            recs.append(dict(variant=lab, **{c: r[c] for c in cols}))
        t = pd.DataFrame(recs)
        for c in cols:
            t[f"d_{c}"] = pd.to_numeric(t[c], errors="coerce") - float(b[c]) if pd.notna(b[c]) else np.nan
        t.round(4).to_csv(os.path.join(out_dir, "ablations.csv"), index=False)
        _tex(t[["variant"] + [c for c in ["test_mean_auroc", "test_macro_f1", "test_ece_cal"] + ext_cols if c in t]].round(3),
             os.path.join(out_dir, "ablations.tex"))
        out["ablations"] = t

    # ---- backbones (identical settings, seed 42)
    bb = allr[(allr.preset == "balanced") & (allr.overrides == "{}") & (allr.holdout == "") & (allr.seed == 42)]
    if bb.backbone.nunique() > 1:
        cols = ["backbone", "val_auroc"] + [c for c in METRICS + ext_cols + ["minutes"] if c in bb]
        t = bb[cols].sort_values("val_auroc", ascending=False)
        t.round(4).to_csv(os.path.join(out_dir, "backbones.csv"), index=False); _tex(t.round(3), os.path.join(out_dir, "backbones.tex"))
        out["backbones"] = t

    # ---- external validation (per source, with 95% CI)
    recs = []
    for name, rd in runs.items():
        s = json.load(open(os.path.join(rd, "summary.json")))
        if not (s.get("backbone") == PROPOSED["backbone"] and s.get("preset") == PROPOSED["preset"]
                and s.get("overrides", "{}") in ("{}", "", None) and s.get("seed") == 42):
            continue
        mp, ep = os.path.join(rd, "eval", "metrics.json"), os.path.join(rd, "eval", "external_metrics.json")
        blocks = {}
        if os.path.exists(mp):
            m = json.load(open(mp))
            blocks["internal test (all sources)"] = m.get("test")
            if "external" in m:
                blocks[f"held-out {s.get('holdout')}"] = m["external"]
        if os.path.exists(ep):
            for src, r in json.load(open(ep)).items():
                blocks[src] = r
        for where, r in blocks.items():
            if not r:
                continue
            rec = dict(model=name, test_set=where, n=r["n"], mean_auroc=r["mean_auroc"], ece_cal=r.get("ece_calibrated"),
                       lung_qc_ok=r.get("seg_ok_rate"))
            for c in CLASSES:
                a, ci = r["auroc"].get(c), (r.get("auroc_ci95") or {}).get(c)
                fin = lambda v: v is not None and np.isfinite(v)
                rec[f"AUROC {c}"] = "" if not fin(a) else (f"{a:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"
                                                           if ci and fin(ci[0]) and fin(ci[1]) else f"{a:.3f}")
            recs.append(rec)
    if recs:
        t = pd.DataFrame(recs)
        t.to_csv(os.path.join(out_dir, "external.csv"), index=False); _tex(t.round(3), os.path.join(out_dir, "external.tex"))
        out["external"] = t

    # ---- predictions of the proposed + hold-out model (for safeguard / report audit)
    pdir = os.path.join(out_dir, "predictions"); os.makedirs(pdir, exist_ok=True)
    for name, rd in runs.items():
        if name in set(allr[is_prop & (allr.overrides == "{}") & (allr.seed == 42)].run):
            for f in glob.glob(os.path.join(rd, "eval", "predictions_*.csv")):
                shutil.copy(f, os.path.join(pdir, f"{name}__{os.path.basename(f)}"))
    try:
        from .safeguard_eval import safeguard_table
        for name in sorted({os.path.basename(f).split("__")[0] for f in glob.glob(os.path.join(pdir, "*.csv"))}):
            pred = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(pdir, f"{name}__*.csv"))], ignore_index=True)
            sg = safeguard_table(pred)
            sg.to_csv(os.path.join(out_dir, f"covid_safeguard__{name}.csv"), index=False)
            out[f"safeguard:{name}"] = sg
            log(f"[tables] COVID-19 safeguard ({name}) written")
    except Exception as e:                                       # never lose the other tables over this one
        log(f"[tables] safeguard skipped: {type(e).__name__}: {e}")
    log(f"[tables] wrote {sorted(os.listdir(out_dir))}")
    return out
