"""Re-summarise a finished report audit from its cases.jsonl, adding the NLI entailment check (CPU is fine).
Use when the Kaggle LLM audit ran without NLI (Hugging Face unreachable). No LLM is called; reports are not changed.

python scripts/add_nli_to_audit.py results/llm_audit
"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from medigraph.report_audit import summarise, NLI

out = sys.argv[1] if len(sys.argv) > 1 else "results/llm_audit"
recs = [json.loads(l) for l in open(os.path.join(out, "cases.jsonl"), encoding="utf-8")]
print(len(recs), "cases from", os.path.abspath(out))
summarise(recs, out, NLI())
print("updated summary.json, summary.tex, sentences.csv, reports.md in", os.path.abspath(out))
