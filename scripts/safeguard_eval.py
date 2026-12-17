"""COVID-19 reporting rule: sensitivity / false-positive rate with and without it, per data source.

python scripts/safeguard_eval.py --pred <run>/eval/predictions_*.csv --out results/safeguard
"""
import argparse, glob, os, sys
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from medigraph.safeguard_eval import safeguard_table

ap = argparse.ArgumentParser()
ap.add_argument("--pred", nargs="+", required=True); ap.add_argument("--out", default="results/safeguard")
a = ap.parse_args()
files = [f for p in a.pred for f in glob.glob(p)]
if not files:
    sys.exit("no prediction files matched")
pred = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
tab = safeguard_table(pred)
os.makedirs(a.out, exist_ok=True)
tab.to_csv(os.path.join(a.out, "covid_safeguard.csv"), index=False)
pd.set_option("display.width", 200, "display.max_columns", 20)
print(tab.round(3).to_string(index=False))
print("\nwrote", os.path.join(a.out, "covid_safeguard.csv"))
