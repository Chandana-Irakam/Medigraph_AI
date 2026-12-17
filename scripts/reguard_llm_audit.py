"""Re-check the cached LLM reports of a finished audit with the CURRENT guard (no LLM call, no new text).

python scripts/reguard_llm_audit.py results/llm_audit
Writes <audit>/reguard_summary.json and <audit>/reguard_cases.csv. Uses the facts stored with each case, i.e. the
exact facts the LLM saw. NLI labels are taken from the audit's sentences.csv (computed on the same text).
"""
import json, os, sys
from collections import Counter
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from medigraph.agent.guard import validate_report, semantic_problems

RULES = [("claims an image finding", "finding_claim"), ("cannot be excluded, but no fact", "unsupported_not_excluded"),
         ("cites facts about", "wrong_citation"), ("impression names", "unflagged_disease_in_impression")]

out = sys.argv[1] if len(sys.argv) > 1 else "results/llm_audit"
recs = [json.loads(l) for l in open(os.path.join(out, "cases.jsonl"), encoding="utf-8")]
recs = [r for r in recs if r.get("llm_text") is not None]
rows = []
for r in recs:
    struct_ok, struct_p = validate_report(r["llm_text"], r["facts"], semantic=False)
    sem = semantic_problems(r["llm_text"], r["facts"])
    row = dict(case_id=r["case_id"], truth=r["truth"], structural_ok=struct_ok, semantic_ok=not sem,
               accepted_new=struct_ok and not sem, semantic_problems=" | ".join(sem))
    for key, name in RULES:
        row[name] = any(key in p for p in sem)
    rows.append(row)
df = pd.DataFrame(rows)
df.to_csv(os.path.join(out, "reguard_cases.csv"), index=False)

sent = pd.read_csv(os.path.join(out, "sentences.csv"))
llm = sent[sent.report.str.startswith("llm")]
def nli_stats(ids):
    g = llm[llm.case_id.isin(ids)]
    uns = (g.n_cited == 0) | (g.unknown_cited.fillna("") != "") | (g.nli_label.fillna("x") != "entailment")
    return dict(n_reports=len(set(ids)), n_sentences=int(len(g)), nli_entailed=float((g.nli_label == "entailment").mean()),
                nli_contradiction=float((g.nli_label == "contradiction").mean()), unsupported=float(uns.mean()))
old_acc = df[df.structural_ok]
S = dict(n_llm=len(df),
         accepted_structural_only=int(df.structural_ok.sum()),
         accepted_with_semantic=int(df.accepted_new.sum()),
         newly_rejected_by_semantic=int((df.structural_ok & ~df.semantic_ok).sum()),
         newly_rejected_by_rule={name: int((old_acc[name]).sum()) for _, name in RULES},
         accepted_structural_only_text=nli_stats(old_acc.case_id),
         accepted_with_semantic_text=nli_stats(df[df.accepted_new].case_id),
         rejected_by_semantic_text=nli_stats(df[df.structural_ok & ~df.semantic_ok].case_id))
json.dump(S, open(os.path.join(out, "reguard_summary.json"), "w"), indent=2)
print(json.dumps(S, indent=2))
