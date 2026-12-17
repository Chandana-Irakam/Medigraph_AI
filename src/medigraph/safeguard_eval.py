"""Quantifies the post hoc COVID-19 reporting rule (paper Sec. III-F) on saved per-image predictions.

For every image the agent's own `select_candidates` node is run twice, once with the rule switched off (COVID-19 is
named whenever its calibrated probability reaches the candidate threshold) and once with it on. With the rule on,
COVID-19 is named only if it is specific (p >= 0.50 and >= 0.15 above every other disease) or the symptom support is
>= 0.50; otherwise it is only mentioned as "cannot be excluded". We report, per data source:

  sensitivity  = share of COVID-19-positive images where COVID-19 is NAMED
  FPR          = share of COVID-19-negative images where COVID-19 is NAMED
  mention rate = share of images where COVID-19 is named OR reported as "cannot be excluded"

Negatives: images whose COVID-19 label is known to be 0, plus every image of a source collected before
December 2019 (Montgomery, Shenzhen, Kermany, NIH, TBX11K), which cannot contain COVID-19.
Needs no GPU: input is predictions_*.csv written by evaluate.full_report / evaluate_external.
"""
from __future__ import annotations
from contextlib import contextmanager
import math
import numpy as np
import pandas as pd

PRE_COVID_SOURCES = {"montgomery", "shenzhen", "kermany", "nih", "tbx11k"}
CLASSES = ["Normal", "Tuberculosis", "Pneumonia", "COVID-19"]


@contextmanager
def covid_rule(enabled: bool):
    from .agent import graph
    saved = graph.COVID_RULE
    graph.COVID_RULE = saved if enabled else {}
    try:
        yield
    finally:
        graph.COVID_RULE = saved


def wilson(k, n, z=1.96):
    if n == 0:
        return (None, None)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(c - h, 4), round(c + h, 4))


def covid_truth(df: pd.DataFrame) -> pd.Series:
    """1 = COVID-19 positive, 0 = negative, NaN = unknown."""
    t = pd.Series(np.nan, index=df.index)
    known = df["mask_COVID-19"] == 1
    t[known] = df.loc[known, "label_COVID-19"].astype(float)
    t[df["source"].isin(PRE_COVID_SOURCES)] = 0.0
    return t


def decide(df: pd.DataFrame, enabled: bool, use_symptoms: bool, cand_thr=0.30) -> pd.DataFrame:
    from .kg import get_kg
    from .agent.graph import make_nodes
    select = make_nodes(get_kg(False), None, cand_thr)[0]
    named, mentioned = [], []
    with covid_rule(enabled):
        for _, r in df.iterrows():
            probs = {c: float(r[f"prob_{c}"]) for c in CLASSES}
            sym = [x for x in str(r.get("symptoms", "") or "").split("|") if x and x != "nan"] if use_symptoms else []
            st = select(dict(probs=probs, symptoms=sym, seg_ok=bool(r.get("seg_ok", True))))
            n = "COVID-19" in st["candidates"]
            named.append(n)
            mentioned.append(n or any(x.startswith("COVID-19 cannot be excluded") for x in st["notes"]))
    return pd.DataFrame({"named": named, "mentioned": mentioned}, index=df.index)


def _rates(truth, flag):
    pos, neg = truth == 1, truth == 0
    kp, np_ = int((flag & pos).sum()), int(pos.sum())
    kn, nn = int((flag & neg).sum()), int(neg.sum())
    return dict(n_pos=np_, sensitivity=(kp / np_) if np_ else None, sens_ci=wilson(kp, np_),
                n_neg=nn, fpr=(kn / nn) if nn else None, fpr_ci=wilson(kn, nn))


def safeguard_table(pred: pd.DataFrame, cand_thr=0.30) -> pd.DataFrame:
    """pred: concatenated predictions_*.csv (needs columns source, split, prob_*, label_*, mask_*)."""
    pred = pred.reset_index(drop=True).copy()
    pred["covid_truth"] = covid_truth(pred)
    pred = pred[pred.covid_truth.notna()]
    conds = {"without rule": decide(pred, False, False, cand_thr),
             "with rule, no symptoms": decide(pred, True, False, cand_thr)}
    if "symptoms" in pred and pred["symptoms"].fillna("").astype(str).str.len().gt(0).any():
        conds["with rule + note symptoms"] = decide(pred, True, True, cand_thr)
    rows = []
    groups = [(f"{sp}:{src}", g) for (sp, src), g in pred.groupby(["split", "source"])]
    groups += [(f"{sp}:ALL", g) for sp, g in pred.groupby("split")]
    for name, g in groups:
        for cond, dec in conds.items():
            if cond.endswith("note symptoms") and not g.get("symptoms", pd.Series("", index=g.index)).fillna("").astype(str).str.len().gt(0).any():
                continue
            d = dec.loc[g.index]
            r = _rates(g.covid_truth, d.named)
            rows.append(dict(group=name, condition=cond, **r,
                             mention_rate=float(d.mentioned.mean()),
                             mention_sens=float(d.mentioned[g.covid_truth == 1].mean()) if (g.covid_truth == 1).any() else None))
    return pd.DataFrame(rows)
