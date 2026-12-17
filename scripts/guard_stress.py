"""Fault-injection test of the report guard on the template reports of a report audit (see medigraph/guard_stress.py).

python scripts/guard_stress.py results/report_audit_v2/cases.jsonl --nli --out results/guard_stress
"""
import argparse, json, os, sys
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from medigraph.guard_stress import stress_test

ap = argparse.ArgumentParser()
ap.add_argument("cases"); ap.add_argument("--nli", action="store_true"); ap.add_argument("--out", default="results/guard_stress")
a = ap.parse_args()
recs = [json.loads(l) for l in open(a.cases, encoding="utf-8")]
nli = None
if a.nli:
    from medigraph.report_audit import NLI
    nli = NLI()
df, summ = stress_test(recs, nli)
os.makedirs(a.out, exist_ok=True)
df.to_csv(os.path.join(a.out, "variants.csv"), index=False)
summ.to_csv(os.path.join(a.out, "summary.csv"), index=False)
pd.set_option("display.width", 200)
print(f"{len(recs)} base reports -> {int((df.kind != 'clean').sum())} corrupted variants")
print(summ.round(3).to_string(index=False))
