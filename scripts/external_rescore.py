"""Re-scores the seed-42 model's EXTERNAL results (Montgomery, Cohen) from saved per-image predictions, CPU only.

Fixes found in the 2026-12-09 audit (docs/09, F9):
  * The COVID-19 reporting rule was designed on 7 images from the Cohen collection, which were then part of the Cohen
    test set. 3 of them are identified (probabilities in demo_screenshots.zip match these files to <= 0.012 on all
    four classes, and their labels agree); they are removed. The other 4 cannot be identified, so every headline
    number is also given as a WORST-CASE interval over removing any 4 further images.
  * Cohen has several images per patient: confidence intervals use a PATIENT-level (cluster) bootstrap.
  * Montgomery: sensitivity/specificity at the threshold chosen on the INTERNAL validation set (no tuning on the
    external set). Operating points at fixed specificity are reported as descriptive only.

python scripts/external_rescore.py <run>/eval/predictions_ext.csv <run>/calibration.json --out results/external_rescore
"""
import argparse, json, os, sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from medigraph.safeguard_eval import decide, covid_truth, wilson
from medigraph.metrics import expected_calibration_error

# file names of the identified rule-design images (see module docstring); match on the last path component
DESIGN_IMAGES = {"16745_2_1.PNG": "demo Normal", "000003-1.jpg": "demo Tuberculosis",
                 "streptococcus-pneumoniae-pneumonia-temporal-evolution-1-day2.jpg": "demo Pneumonia"}
N_UNIDENTIFIED = 4
CLASSES = ["Normal", "Tuberculosis", "Pneumonia", "COVID-19"]


def cluster_boot_auc(y, p, groups, n=2000, seed=0):
    rng = np.random.RandomState(seed)
    ug = np.unique(groups); idx = {g: np.where(groups == g)[0] for g in ug}
    out = []
    for _ in range(n):
        i = np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])
        if 0 < y[i].sum() < len(i):
            out.append(roc_auc_score(y[i], p[i]))
    return [round(float(np.percentile(out, 2.5)), 3), round(float(np.percentile(out, 97.5)), 3)]


def worst_case_auc(y, p, r):
    """Min and max AUROC after removing any r images (greedy, one at a time: removing the image whose
    removal moves the AUROC most). Greedy is a close, not exact, bound; it is reported as such."""
    lo_hi = []
    for sign in (+1, -1):
        keep = np.ones(len(y), bool)
        for _ in range(r):
            best, best_v = None, None
            for j in np.where(keep)[0]:
                keep[j] = False
                v = roc_auc_score(y[keep], p[keep])
                keep[j] = True
                if best_v is None or sign * v < sign * best_v:
                    best, best_v = j, v
            keep[best] = False
        lo_hi.append(round(float(roc_auc_score(y[keep], p[keep])), 3))
    return lo_hi


def rate_bounds(k, n, r):
    """Exact range of k/n after removing up to r of the n images (removed ones may or may not be among the k)."""
    vals = [(k - a) / (n - a - b) for a in range(0, min(r, k) + 1) for b in range(0, min(r - a, n - k) + 1) if n - a - b > 0]
    return [round(min(vals), 3), round(max(vals), 3)]


def auc_block(d, cls, groups_col="patient", r=0):
    s = d[f"mask_{cls}"] == 1
    y, p = d.loc[s, f"label_{cls}"].values.astype(int), d.loc[s, f"prob_{cls}"].values
    if not (0 < y.sum() < len(y)):
        return None
    g = d.loc[s, groups_col].fillna(pd.Series(d.loc[s].index.astype(str), index=d.loc[s].index)).astype(str).values
    out = dict(n=int(s.sum()), n_pos=int(y.sum()), n_patients=int(len(np.unique(g))), auroc=round(float(roc_auc_score(y, p)), 3),
               ci95_patient_bootstrap=cluster_boot_auc(y, p, g))
    if r:
        out[f"worst_case_auroc_removing_{r}"] = worst_case_auc(y, p, r)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pred"); ap.add_argument("calibration"); ap.add_argument("--out", default="results/external_rescore")
    a = ap.parse_args()
    d = pd.read_csv(a.pred)
    cal = json.load(open(a.calibration))
    th = dict(zip(cal["classes"], cal["thresholds"])); T = dict(zip(cal["classes"], cal["temperature"]))
    d["file"] = d.path.astype(str).str.replace("\\", "/").str.split("/").str[-1]
    found = d[d.file.isin(DESIGN_IMAGES)]
    assert len(found) == len(DESIGN_IMAGES), f"design images not all found: {sorted(found.file)}"
    R = {"design_images_removed": {f: DESIGN_IMAGES[f] for f in found.file}, "design_images_unidentified": N_UNIDENTIFIED}

    # ---------------- Cohen
    co_all = d[d.source == "cohen"]
    co = co_all[~co_all.file.isin(DESIGN_IMAGES)]
    R["cohen"] = {"n_images_before": int(len(co_all)), "n_images": int(len(co)), "n_patients": int(co.patient.nunique())}
    for cls in ["Normal", "Pneumonia", "COVID-19"]:
        R["cohen"][f"auroc_{cls}"] = auc_block(co, cls, r=N_UNIDENTIFIED if cls == "COVID-19" else 0)
        R["cohen"][f"auroc_{cls}_before_removal"] = auc_block(co_all, cls)["auroc"] if auc_block(co_all, cls) else None
    # COVID-19 vs other pneumonia only (removes the Normal-vs-disease part of the task)
    pn = co[(co["mask_COVID-19"] == 1) & ((co["label_COVID-19"] == 1) | (co["label_Pneumonia"] == 1))]
    R["cohen"]["auroc_COVID_vs_other_pneumonia"] = auc_block(pn, "COVID-19", r=N_UNIDENTIFIED)

    # ---------------- COVID-19 reporting rule (sensitivity = named when positive; FPR = named when negative)
    ext = d[~d.file.isin(DESIGN_IMAGES)].copy()
    ext["covid_truth"] = covid_truth(ext)
    ext = ext[ext.covid_truth.notna()]
    rows = []
    for name, g in [("cohen", ext[ext.source == "cohen"]), ("montgomery", ext[ext.source == "montgomery"]), ("external all", ext)]:
        for cond, (on, sym) in {"without rule": (False, False), "with rule, no symptoms": (True, False),
                                "with rule + note symptoms": (True, True)}.items():
            dec = decide(g, on, sym)
            pos, neg = g.covid_truth == 1, g.covid_truth == 0
            kp, kn = int((dec.named & pos).sum()), int((dec.named & neg).sum())
            rows.append(dict(group=name, condition=cond, n_pos=int(pos.sum()), n_neg=int(neg.sum()),
                             sensitivity=round(kp / pos.sum(), 3) if pos.sum() else None, sens_ci=wilson(kp, int(pos.sum())),
                             sens_worst_case=rate_bounds(kp, int(pos.sum()), N_UNIDENTIFIED) if pos.sum() else None,
                             fpr=round(kn / neg.sum(), 3) if neg.sum() else None, fpr_ci=wilson(kn, int(neg.sum())),
                             fpr_worst_case=rate_bounds(kn, int(neg.sum()), N_UNIDENTIFIED) if neg.sum() else None,
                             mention_rate=round(float(dec.mentioned.mean()), 3)))
    safeguard = pd.DataFrame(rows)

    # ---------------- Montgomery (no design images there; one image per patient)
    mo = d[d.source == "montgomery"]
    s = mo["mask_Tuberculosis"] == 1
    y, p = mo.loc[s, "label_Tuberculosis"].values.astype(int), mo.loc[s, "prob_Tuberculosis"].values
    t = th["Tuberculosis"]
    tp, fn = int(((p >= t) & (y == 1)).sum()), int(((p < t) & (y == 1)).sum())
    tn, fp = int(((p < t) & (y == 0)).sum()), int(((p >= t) & (y == 0)).sum())
    fpr_c, tpr_c, thr_c = roc_curve(y, p)
    desc = {}
    for spec in (0.95, 0.90, 0.80):
        ok = (1 - fpr_c) >= spec
        desc[f"sensitivity_at_specificity_{spec}"] = round(float(tpr_c[ok].max()), 3)
    z_tb = mo.loc[s, "logit_Tuberculosis"].values
    p_raw = 1 / (1 + np.exp(-z_tb))
    R["montgomery"] = {
        "n": int(s.sum()), "n_tb": int(y.sum()), "n_normal": int((y == 0).sum()),
        "lung_qc_ok": int(mo.seg_ok.sum()),
        "tb_auroc": round(float(roc_auc_score(y, p)), 3),
        "tb_auroc_ci95_bootstrap": cluster_boot_auc(y, p, mo.loc[s, "patient"].astype(str).values),
        "threshold_from_internal_validation": round(t, 2),
        "at_validation_threshold": {"TP": tp, "FN": fn, "TN": tn, "FP": fp,
                                    "sensitivity": round(tp / (tp + fn), 3), "sens_ci": wilson(tp, tp + fn),
                                    "specificity": round(tn / (tn + fp), 3), "spec_ci": wilson(tn, tn + fp)},
        "descriptive_only_threshold_chosen_on_montgomery": desc,
        "tb_ece_raw": round(float(expected_calibration_error(y[:, None], p_raw[:, None], np.ones((len(y), 1)))), 3),
        "tb_ece_temperature_scaled": round(float(expected_calibration_error(y[:, None], p[:, None], np.ones((len(y), 1)))), 3),
        "tb_temperature": round(T["Tuberculosis"], 3),
        "mean_prob_tb_positives": round(float(p[y == 1].mean()), 3), "mean_prob_tb_negatives": round(float(p[y == 0].mean()), 3),
    }

    os.makedirs(a.out, exist_ok=True)
    json.dump(R, open(os.path.join(a.out, "summary.json"), "w"), indent=2)
    safeguard.to_csv(os.path.join(a.out, "covid_safeguard_rescored.csv"), index=False)
    print(json.dumps(R, indent=1))
    pd.set_option("display.width", 250, "display.max_columns", 20)
    print(safeguard.to_string(index=False))


if __name__ == "__main__":
    main()
