"""Builds every result table of the paper from the per-image prediction files of the controlled reruns (CPU only).

python scripts/final_results.py --out results/final

Inputs (extracted Kaggle exports):
  results/rerun_partA/<run>/   seeds 7, 2025, Shenzhen hold-out, and the seed-42 reference
  results/rerun_partB/<run>/   the three ablations
Method:
  * Every internal comparison uses the SAME 4,019 test images (matched by id), so differences are PAIRED.
  * 95% CIs: bootstrap over patients (image id where no patient id exists), 2,000 replicates, same resamples
    for both models of a pair.
  * An ablation effect is called real only if (a) its paired CI excludes 0 and (b) |delta| exceeds the largest
    paired difference between training seeds of the SAME configuration (seed noise).
  * Cohen excludes the 3 identified COVID-rule design images (docs/09 sec. 11.1).
"""
import argparse, json, os, sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from medigraph.metrics import expected_calibration_error
from medigraph.safeguard_eval import wilson

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
C = ["Normal", "Tuberculosis", "Pneumonia", "COVID-19"]
DESIGN = {"16745_2_1.PNG", "000003-1.jpg", "streptococcus-pneumoniae-pneumonia-temporal-evolution-1-day2.jpg"}
RUNS = {
    "proposed (seed 42)": "rerun_partA/convnext_tiny_balanced_seed42",
    "seed 7": "rerun_partA/convnext_tiny_balanced_seed7",
    "seed 2025": "rerun_partA/convnext_tiny_balanced_seed2025",
    "full image (no lung mask)": "rerun_partB/abl_no_lung_convnext_tiny_balanced",
    "unknown labels as negative": "rerun_partB/abl_naive_loss_convnext_tiny_balanced",
    "masked BCE (no focal)": "rerun_partB/abl_masked_bce_convnext_tiny_balanced",
}
B = 2000


def load(run, kind):
    return pd.read_csv(os.path.join(ROOT, RUNS.get(run, run), "eval", f"predictions_{kind}.csv"))


def clusters(d):
    g = d["patient"].astype(str).where(d["patient"].notna(), "img" + d["id"].astype(str))
    return (d["source"].astype(str) + ":" + g).values


def mean_auc(d, cls=C):
    out = []
    for c in cls:
        s = d[f"mask_{c}"].values == 1
        y = d[f"label_{c}"].values[s]
        out.append(roc_auc_score(y, d[f"prob_{c}"].values[s]) if 0 < y.sum() < len(y) else np.nan)
    return float(np.nanmean(out)), out


def boot_index(groups, seed=0):
    rng = np.random.RandomState(seed)
    ug, inv = np.unique(groups, return_inverse=True)
    members = [np.where(inv == k)[0] for k in range(len(ug))]
    for _ in range(B):
        yield np.concatenate([members[k] for k in rng.randint(0, len(ug), len(ug))])


def paired(a, b, cls=C):
    """a, b: prediction frames of two models on the same images. Returns delta (b - a) and its 95% CI."""
    m = a.merge(b, on="id", suffixes=("_a", ""))
    assert len(m) == len(a) == len(b), f"image sets differ: {len(a)} vs {len(b)} vs matched {len(m)}"
    A = m[[f"prob_{c}_a" for c in cls]].rename(columns=lambda s: s[:-2]).assign(
        **{f"mask_{c}": m[f"mask_{c}"] for c in cls}, **{f"label_{c}": m[f"label_{c}"] for c in cls})
    d0 = mean_auc(m, cls)[0] - mean_auc(A, cls)[0]
    ds = []
    for i in boot_index(clusters(m)):
        mi, Ai = m.iloc[i], A.iloc[i]
        ds.append(mean_auc(mi, cls)[0] - mean_auc(Ai, cls)[0])
    lo, hi = np.nanpercentile(ds, [2.5, 97.5])
    return round(d0, 4), [round(lo, 4), round(hi, 4)]


def auc_ci(d, cls=C):
    v = mean_auc(d, cls)
    bs = [mean_auc(d.iloc[i], cls)[0] for i in boot_index(clusters(d))]
    return round(v[0], 4), [round(x, 4) for x in np.nanpercentile(bs, [2.5, 97.5])], [round(x, 4) for x in v[1]]


def ece(d, cls=C):
    y = d[[f"label_{c}" for c in cls]].values; p = d[[f"prob_{c}" for c in cls]].values; m = d[[f"mask_{c}" for c in cls]].values
    return round(float(expected_calibration_error(y, p, m)), 4)


def sens_spec(d, cls, thr):
    s = d[f"mask_{cls}"] == 1
    y, p = d.loc[s, f"label_{cls}"].values, d.loc[s, f"prob_{cls}"].values
    tp, fn = int(((p >= thr) & (y == 1)).sum()), int(((p < thr) & (y == 1)).sum())
    tn, fp = int(((p < thr) & (y == 0)).sum()), int(((p >= thr) & (y == 0)).sum())
    return dict(threshold=round(thr, 2), sensitivity=round(tp / (tp + fn), 3), sens_ci=wilson(tp, tp + fn),
                specificity=round(tn / (tn + fp), 3), spec_ci=wilson(tn, tn + fp), TP=tp, FN=fn, TN=tn, FP=fp)


def thr(run, cls):
    cal = json.load(open(os.path.join(ROOT, RUNS.get(run, run), "calibration.json")))
    return dict(zip(cal["classes"], cal["thresholds"]))[cls]


def external(run):
    e = load(run, "ext")
    e = e[~e.path.astype(str).str.split("/").str[-1].isin(DESIGN)]
    return e[e.source == "montgomery"], e[e.source == "cohen"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=os.path.join(ROOT, "final")); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    R = {}
    test = {r: load(r, "test") for r in RUNS}

    # ---------------- 1. internal test, every run (same 4,019 images)
    rows = []
    for r, d in test.items():
        v, ci, per = auc_ci(d)
        s = json.load(open(os.path.join(ROOT, RUNS[r], "summary.json")))
        rows.append(dict(model=r, n_test=len(d), mean_auroc=v, ci95=ci, **{f"auroc_{c}": x for c, x in zip(C, per)},
                         acc_4class=round(s["test_acc"], 4), macro_f1=round(s["test_macro_f1"], 4), ece_cal=ece(d),
                         best_epoch=s.get("best_epoch"), gap_at_best=round(s.get("gap_at_best") or np.nan, 4), verdict=s.get("verdict")))
    internal = pd.DataFrame(rows)

    # ---------------- 2. seed variance (3 training seeds, fixed split)
    seeds = internal[internal.model.isin(["proposed (seed 42)", "seed 7", "seed 2025"])]
    num = ["mean_auroc"] + [f"auroc_{c}" for c in C] + ["acc_4class", "macro_f1", "ece_cal"]
    R["seeds_mean_sd"] = {k: [round(seeds[k].mean(), 4), round(seeds[k].std(ddof=1), 4)] for k in num}
    seed_pairs = {}
    for x, y in [("proposed (seed 42)", "seed 7"), ("proposed (seed 42)", "seed 2025"), ("seed 7", "seed 2025")]:
        seed_pairs[f"{y} - {x}"] = paired(test[x], test[y])
    R["seed_pair_deltas"] = seed_pairs
    noise = max(abs(v[0]) for v in seed_pairs.values())
    R["seed_noise_max_abs_delta_mean_auroc"] = noise

    # ---------------- 3. external, every run
    ext_rows = []
    for r in RUNS:
        mo, co = external(r)
        t = thr(r, "Tuberculosis")
        ext_rows.append(dict(model=r,
                             montgomery_tb_auroc=round(roc_auc_score(mo.label_Tuberculosis, mo.prob_Tuberculosis), 4),
                             montgomery_tb_at_val_thr=sens_spec(mo, "Tuberculosis", t),
                             cohen_covid_auroc=round(mean_auc(co, ["COVID-19"])[0], 4),
                             cohen_mean_auroc=round(mean_auc(co, ["Normal", "Pneumonia", "COVID-19"])[0], 4)))
    ext = pd.DataFrame(ext_rows)
    R["seeds_external_mean_sd"] = {k: [round(ext[ext.model.isin(seeds.model)][k].mean(), 4),
                                       round(ext[ext.model.isin(seeds.model)][k].std(ddof=1), 4)]
                                   for k in ["montgomery_tb_auroc", "cohen_covid_auroc"]}

    # ---------------- 4. ablations: paired vs the proposed model (same seed 42, same images)
    ab = []
    base_mo, base_co = external("proposed (seed 42)")
    for r in ["full image (no lung mask)", "unknown labels as negative", "masked BCE (no focal)"]:
        d, ci = paired(test["proposed (seed 42)"], test[r])
        mo, co = external(r)
        dm, cim = paired(base_mo, mo, ["Tuberculosis"])
        dc, cic = paired(base_co, co, ["COVID-19"])
        ab.append(dict(ablation=r, delta_internal_mean_auroc=d, ci95=ci,
                       exceeds_seed_noise=bool(abs(d) > noise), ci_excludes_0=bool(ci[0] > 0 or ci[1] < 0),
                       delta_montgomery_tb_auroc=dm, ci95_montgomery=cim, ci_m_excludes_0=bool(cim[0] > 0 or cim[1] < 0),
                       delta_cohen_covid_auroc=dc, ci95_cohen=cic))
    ablations = pd.DataFrame(ab)

    # ---------------- 5. Shenzhen hold-out (Shenzhen never seen in training/validation)
    sz = load("rerun_partA/convnext_tiny_balanced_holdout-shenzhen", "external")
    v, ci, per = auc_ci(sz, ["Tuberculosis"])
    t = thr("rerun_partA/convnext_tiny_balanced_holdout-shenzhen", "Tuberculosis")
    hs = json.load(open(os.path.join(ROOT, "rerun_partA/convnext_tiny_balanced_holdout-shenzhen/summary.json")))
    R["shenzhen_holdout"] = dict(n=len(sz), n_tb=int(sz.label_Tuberculosis.sum()), tb_auroc=v, tb_auroc_ci95=ci,
                                 normal_auroc=round(mean_auc(sz, ["Normal"])[0], 4),
                                 at_validation_threshold=sens_spec(sz, "Tuberculosis", t),
                                 tb_ece_cal=ece(sz, ["Tuberculosis"]),
                                 internal_test_mean_auroc_without_shenzhen=round(hs["test_mean_auroc"], 4),
                                 montgomery_tb_auroc=round(hs["ext_montgomery_auroc_Tuberculosis"], 4))

    internal.to_csv(os.path.join(a.out, "internal_all_runs.csv"), index=False)
    ext.to_csv(os.path.join(a.out, "external_all_runs.csv"), index=False)
    ablations.to_csv(os.path.join(a.out, "ablations_paired.csv"), index=False)
    json.dump(R, open(os.path.join(a.out, "summary.json"), "w"), indent=2, default=str)
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 60)
    print(internal.to_string(index=False)); print()
    print(ext.drop(columns=["montgomery_tb_at_val_thr"]).to_string(index=False)); print()
    print(ablations.to_string(index=False)); print()
    print(json.dumps(R, indent=1, default=str))


if __name__ == "__main__":
    main()
