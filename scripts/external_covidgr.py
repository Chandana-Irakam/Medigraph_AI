"""Second external COVID-19 test on COVIDGR-1.0, exactly as pre-registered in docs/09 section 13. CPU is enough.

python scripts/external_covidgr.py --root <extracted COVIDGR folder> --out results/external_covidgr

Layout: the script looks for a folder of COVID-positive images and a folder of negatives anywhere under --root
(names P / positive / covid / pos  and  N / negative / neg, case-insensitive). Severity groups are taken from the
folder names under the positive folder (normal-pcr+ / mild / moderate / severe) or from a CSV given with
--severity_csv (columns: file name, severity). If the layout is ambiguous it stops and prints the tree.

Nothing here is fitted on COVIDGR: every model uses its own internal-validation temperature and thresholds.
"""
import argparse, glob, json, os, re, sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from medigraph.inference import MediGraphPredictor
from medigraph.safeguard_eval import decide, wilson, CLASSES

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
MODELS = {  # name -> model dir (best.pt + calibration.json)
    "proposed (seed 42)": "models/run",
    "seed 7": "results/rerun_partA/convnext_tiny_balanced_seed7",
    "seed 2025": "results/rerun_partA/convnext_tiny_balanced_seed2025",
    "full image (no lung mask)": "results/rerun_partB/abl_no_lung_convnext_tiny_balanced",
}
IMG = re.compile(r"\.(png|jpe?g|bmp|tiff?)$", re.I)
POS, NEG = {"p", "positive", "positives", "pos", "covid", "covid-19", "covid19"}, {"n", "negative", "negatives", "neg", "non-covid"}
SEV = {"normal-pcr+": "Normal-PCR+", "normal_pcr+": "Normal-PCR+", "normal-pcr": "Normal-PCR+", "normalpcr+": "Normal-PCR+",
       "mild": "Mild", "moderate": "Moderate", "severe": "Severe"}
B = 2000


def tree(root, depth=3):
    for d, sub, files in os.walk(root):
        lvl = d[len(root):].count(os.sep)
        if lvl <= depth:
            n = sum(bool(IMG.search(f)) for f in files)
            print("  " * lvl + os.path.basename(d) + f"/  ({n} images)")


def find_dirs(root):
    pos, neg = [], []
    for d, sub, files in os.walk(root):
        name = os.path.basename(d).lower()
        (pos if name in POS else neg if name in NEG else []).append(d)
    if len(pos) != 1 or len(neg) != 1:
        print(f"Could not find exactly one positive and one negative folder (found {pos} / {neg}). Tree:"); tree(root)
        sys.exit(2)
    return pos[0], neg[0]


def list_images(root, label, pos_dir):
    rows = []
    for d, sub, files in os.walk(root):
        for f in sorted(files):
            if IMG.search(f):
                rel = os.path.relpath(d, pos_dir).lower() if label == 1 else ""
                sev = next((SEV[p] for p in re.split(r"[\\/]", rel) if p in SEV), "") if label == 1 else "Negative"
                rows.append(dict(path=os.path.join(d, f), file=f, covid=label, severity=sev))
    return rows


def boot_auc(y, p, seed=0):
    rng = np.random.RandomState(seed); n = len(y); out = []
    for _ in range(B):
        i = rng.randint(0, n, n)
        if 0 < y[i].sum() < n:
            out.append(roc_auc_score(y[i], p[i]))
    return [round(float(x), 4) for x in np.percentile(out, [2.5, 97.5])]


def score(pred, df):
    rows = []
    for k, r in df.iterrows():
        try:
            o = pred.predict(r.path, with_cam=False)
            rows.append(dict(read_ok=True, seg_ok=o["seg_ok"], lung_area=o["lung_area"], **{f"prob_{c}": o["probs"][c] for c in CLASSES}))
        except Exception as e:  # unreadable file: counted and reported, never silently dropped
            rows.append(dict(read_ok=False, error=str(e)[:200]))
        if (k + 1) % 100 == 0:
            print(f"    {k + 1}/{len(df)}", flush=True)
    return pd.concat([df.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


def analyse(d, thr_covid):
    d = d[d.read_ok].copy()
    y, p = d.covid.values, d["prob_COVID-19"].values
    res = dict(n=len(d), n_pos=int(y.sum()), n_neg=int((1 - y).sum()),
               covid_auroc=round(float(roc_auc_score(y, p)), 4), covid_auroc_ci95=boot_auc(y, p),
               seg_ok_rate=round(float(d.seg_ok.mean()), 3))
    ok = d[d.seg_ok]
    if 0 < ok.covid.sum() < len(ok):
        res["covid_auroc_seg_ok_only"] = round(float(roc_auc_score(ok.covid, ok["prob_COVID-19"])), 4)
        res["n_seg_ok"] = len(ok)
    tp, fn = int(((p >= thr_covid) & (y == 1)).sum()), int(((p < thr_covid) & (y == 1)).sum())
    tn, fp = int(((p < thr_covid) & (y == 0)).sum()), int(((p >= thr_covid) & (y == 0)).sum())
    res["at_validation_threshold"] = dict(threshold=round(thr_covid, 2), sensitivity=round(tp / max(tp + fn, 1), 3),
                                          sens_ci=wilson(tp, tp + fn), specificity=round(tn / max(tn + fp, 1), 3),
                                          spec_ci=wilson(tn, tn + fp), TP=tp, FN=fn, TN=tn, FP=fp)
    neg = d[d.covid == 0]
    res["auroc_by_severity_vs_all_negatives"] = {}
    for s in ["Normal-PCR+", "Mild", "Moderate", "Severe"]:
        g = d[(d.covid == 1) & (d.severity == s)]
        if len(g):
            yy = np.r_[np.ones(len(g)), np.zeros(len(neg))]; pp = np.r_[g["prob_COVID-19"].values, neg["prob_COVID-19"].values]
            res["auroc_by_severity_vs_all_negatives"][s] = dict(n=len(g), auroc=round(float(roc_auc_score(yy, pp)), 4), ci95=boot_auc(yy, pp))
    res["mean_prob_covid"] = dict(positives=round(float(p[y == 1].mean()), 3), negatives=round(float(p[y == 0].mean()), 3))
    return res


def rule_table(d):
    d = d[d.read_ok].copy()
    rows = []
    for enabled in (False, True):
        f = decide(d, enabled, use_symptoms=False)["named"].values
        y = d.covid.values
        kp, kn = int((f & (y == 1)).sum()), int((f & (y == 0)).sum())
        rows.append(dict(rule="with rule" if enabled else "without rule",
                         sensitivity=round(kp / max(y.sum(), 1), 3), sens_ci=wilson(kp, int(y.sum())),
                         false_alarm_rate=round(kn / max((1 - y).sum(), 1), 3), fpr_ci=wilson(kn, int((1 - y).sum()))))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--out", default=os.path.join(HERE, "results", "external_covidgr"))
    ap.add_argument("--unet", default=os.path.join(HERE, "models", "lung_unet.pt"))
    ap.add_argument("--severity_csv", default=""); ap.add_argument("--models", default="all", help="'all' or 'primary'")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    pos_dir, neg_dir = find_dirs(a.root)
    df = pd.DataFrame(list_images(pos_dir, 1, pos_dir) + list_images(neg_dir, 0, pos_dir))
    if a.severity_csv:
        s = pd.read_csv(a.severity_csv); s.columns = ["stem", "sev_csv"] + list(s.columns[2:])
        s["stem"] = s["stem"].astype(str).map(lambda x: os.path.splitext(x.strip())[0])
        df["stem"] = df["file"].map(lambda x: os.path.splitext(x)[0])
        df = df.merge(s[["stem", "sev_csv"]], on="stem", how="left")
        pos = df.covid == 1
        df.loc[pos, "severity"] = df.loc[pos, "sev_csv"].map(lambda x: SEV.get(str(x).strip().lower(), "") if pd.notna(x) else "")
        print(f"[covidgr] severity matched for {int((pos & df.sev_csv.notna()).sum())}/{int(pos.sum())} positives; "
              f"{int((~pos & df.sev_csv.notna()).sum())} negatives appear in the severity CSV")
        df = df.drop(columns=["sev_csv", "stem"])
    print(f"[covidgr] positives {int(df.covid.sum())} from {pos_dir}; negatives {int((1 - df.covid).sum())} from {neg_dir}")
    print("[covidgr] severity counts:", df[df.covid == 1].severity.replace("", "unknown").value_counts().to_dict())

    names = list(MODELS) if a.models == "all" else ["proposed (seed 42)"]
    report = {}
    for name in names:
        mdir = os.path.join(HERE, MODELS[name])
        if not os.path.exists(os.path.join(mdir, "best.pt")):
            print(f"[covidgr] {name}: no checkpoint at {mdir}, skipped"); continue
        print(f"[covidgr] scoring with {name}")
        pred = MediGraphPredictor(mdir, a.unet)
        d = score(pred, df)
        tag = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
        d.to_csv(os.path.join(a.out, f"predictions_{tag}.csv"), index=False)
        thr = float(dict(zip(pred.cfg.classes, pred.thr))["COVID-19"])
        report[name] = analyse(d, thr)
        report[name]["n_unreadable"] = int((~d.read_ok).sum())
        if name == "proposed (seed 42)":
            report[name]["covid_rule"] = rule_table(d)
        print(json.dumps(report[name], indent=1))
    seeds = [report[k]["covid_auroc"] for k in ["proposed (seed 42)", "seed 7", "seed 2025"] if k in report]
    if len(seeds) == 3:
        report["seeds_mean_sd_covid_auroc"] = [round(float(np.mean(seeds)), 4), round(float(np.std(seeds, ddof=1)), 4)]
    json.dump(report, open(os.path.join(a.out, "summary.json"), "w"), indent=2, default=str)
    print(f"[covidgr] wrote {a.out}/summary.json")


if __name__ == "__main__":
    main()
