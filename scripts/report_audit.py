"""Report evaluation: guard rejection rate + NLI entailment + clinician review sheet.

python scripts/report_audit.py --pred results/paper_tables/predictions/*.csv --n 50 --nli
    --pred      predictions_*.csv from the Kaggle bundle (real model outputs). Omit to use probability scenarios.
    --no_llm    template only (no Ollama)          --nli   add sentence-level entailment (downloads ~0.7 GB once)
Resumable: re-running continues from <out>/cases.jsonl.
"""
import argparse, glob, json, os, sys
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from medigraph.report_audit import make_cases, run_audit, NLI
from medigraph.agent.llm import OllamaLLM

ap = argparse.ArgumentParser()
ap.add_argument("--pred", nargs="*", default=[]); ap.add_argument("--n", type=int, default=50)
ap.add_argument("--out", default="results/report_audit"); ap.add_argument("--no_llm", action="store_true")
ap.add_argument("--nli", action="store_true"); ap.add_argument("--model", default="llama3.1:8b")
ap.add_argument("--timeout", type=int, default=600); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--cases", help="reuse the case inputs of an earlier audit's cases.jsonl instead of sampling")
a = ap.parse_args()

files = [f for p in a.pred for f in glob.glob(p)]
pred = pd.concat([pd.read_csv(f) for f in files], ignore_index=True) if files else None
print(f"cases from {'%d prediction files' % len(files) if files else 'probability scenarios (no --pred given)'}")
if a.cases:
    KEEP = ["case_id", "truth", "source", "seg_ok", "probs", "symptoms", "symptom_mode"]
    cases = [{k: r[k] for k in KEEP} for r in map(json.loads, open(a.cases, encoding="utf-8"))]
    print(f"{len(cases)} cases reused from {a.cases}")
else:
    cases = make_cases(pred, a.n, a.seed)
llm = None
if not a.no_llm:
    llm = OllamaLLM(model=a.model, timeout=a.timeout)
    if not llm.available():
        sys.exit("Ollama is not running (http://localhost:11434). Start it, `ollama pull %s`, or pass --no_llm." % a.model)
nli = NLI() if a.nli else None
run_audit(cases, a.out, llm, nli)
print("\nwrote", os.path.abspath(a.out), "-> summary.json, summary.tex, sentences.csv (clinician columns), reports.md")
