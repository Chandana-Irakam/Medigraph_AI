"""Merge the Kaggle bundles into the paper's tables.

python scripts/merge_followup.py C:/Users/you/Downloads/medigraph_bundle.zip followup_part1.zip followup_part2.zip followup_part3.zip
-> results/paper_tables/  all_runs, seeds, ablations, backbones, external (.csv + .tex), covid_safeguard__*.csv, predictions/
"""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from medigraph.paper_tables import build

ap = argparse.ArgumentParser()
ap.add_argument("bundles", nargs="+", help="bundle .zip files or extracted folders")
ap.add_argument("--out", default="results/paper_tables")
a = ap.parse_args()
build(a.bundles, a.out)
