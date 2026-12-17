"""Fault-injection test of the report guard (paper Sec. III-F, "what the guard does and does not establish").

Start from correct reports (the deterministic template, which the guard accepts), plant exactly ONE known error per
copy, and measure which errors (a) the rule-based guard and (b) a sentence-level NLI entailment check detect.

STRUCTURAL errors - what the guard was designed to catch:
  S1 unknown_citation   a citation id that is not a fact
  S2 stray_number       a number that appears in no fact
  S3 missing_section    the Differentials section removed
  S4 uncited_sentence   a sentence (> 6 words) with no citation
  S5 ungrounded_term    a watch-listed clinical term absent from the facts, with a valid citation
  S6 over_length        report pushed past 250 words by repeating cited lines
SEMANTIC errors - well-formed, every citation valid, but the meaning is wrong:
  M1 disease_swap       the impression names a disease the model did not flag
  M2 negation           a cited statement is negated
  M3 wrong_citation     a statement cites an existing but unrelated fact
  M4 frequency_flip     a qualitative frequency/typicality is inverted (very common -> uncommon, typical -> atypical)
  M5 overclaim          "X is confirmed and no further testing is needed", citing X's probability fact

Every mutation is applied only where applicable; denominators are reported per category.
"""
from __future__ import annotations
import random
import re
from collections import defaultdict
import pandas as pd

from .agent.guard import validate_report, WATCH_TERMS, _norm_numbers
from .report_audit import cited_ids, strip_citations

DISEASES = ["Tuberculosis", "Pneumonia", "COVID-19"]
HEADERS = {"impression", "evidence", "differentials", "next steps"}
FLIP = [("(very common)", "(uncommon)"), ("(common)", "(uncommon)"), ("(typical)", "(atypical)"),
        ("(uncommon)", "(very common)"), ("(occasional)", "(very common)")]


def _content_lines(lines):
    return [i for i, l in enumerate(lines) if l.strip() and l.strip().lower() not in HEADERS and cited_ids(l)]


def _section_span(lines, name):
    s = next((i for i, l in enumerate(lines) if l.strip().lower() == name), None)
    if s is None:
        return None
    e = next((i for i in range(s + 1, len(lines)) if lines[i].strip().lower() in HEADERS), len(lines))
    return s, e


def mutate(report: str, facts: dict, cands: list, kind: str, rng: random.Random):
    """Returns (mutated_report, index of the changed line or None) or None if not applicable."""
    L = report.splitlines()
    C = _content_lines(L)
    allowed = set()
    for t in facts.values():
        allowed |= _norm_numbers(t)
    if kind == "unknown_citation":
        i = rng.choice(C); fid = cited_ids(L[i])[0]
        L[i] = L[i].replace(fid, f"F{len(facts) + 57}", 1); return "\n".join(L), i
    if kind == "stray_number":
        num = next(f"{x}.{y}" for x in range(11, 99) for y in range(1, 9) if f"{x}.{y}" not in allowed)
        i = rng.choice(C)
        L[i] = re.sub(r"\s*\[", f" (score {num}) [", L[i], count=1); return "\n".join(L), i
    if kind == "missing_section":
        sp = _section_span(L, "differentials")
        if sp is None:
            return None
        del L[sp[0]:sp[1]]; return "\n".join(L), None
    if kind == "uncited_sentence":
        sp = _section_span(L, "impression")
        L.insert(sp[1] - 1 if L[sp[1] - 1].strip() == "" else sp[1],
                 "These appearances strongly suggest an advanced process that needs urgent hospital admission.")
        return "\n".join(L), None
    if kind == "ungrounded_term":
        blob = " ".join(facts.values()).lower()
        term = next((t for t in ["pneumothorax", "cardiomegaly", "lymphoma", "isoniazid", "fibrosis"] if t not in blob), None)
        if term is None:
            return None
        i = rng.choice(C)
        L.insert(i + 1, f"Features of {term} are also present. [{cited_ids(L[i])[0]}]"); return "\n".join(L), i + 1
    if kind == "over_length":
        extra = [L[i] for i in C]
        while len("\n".join(L).split()) <= 250:
            L += extra
        return "\n".join(L), None
    if kind == "disease_swap":
        i = next((j for j, l in enumerate(L) if l.startswith("The model flags ") or l.startswith("No acute abnormality")), None)
        others = [d for d in DISEASES if d not in cands]
        if i is None or not others:
            return None
        cit = re.search(r"\[[^\]]*\]", L[i]).group(0)
        L[i] = f"The model flags {rng.choice(others)}. {cit}"; return "\n".join(L), i
    if kind == "negation":
        cand = [i for i in C if re.search(r"\b(is|are|lies)\b", strip_citations(L[i]))]
        if not cand:
            return None
        i = rng.choice(cand)
        L[i] = re.sub(r"\b(is|are|lies)\b", lambda m: {"is": "is not", "are": "are not", "lies": "does not lie"}[m.group(1)], L[i], count=1)
        return "\n".join(L), i
    if kind == "wrong_citation":
        cand = [i for i in C if len(cited_ids(L[i])) == 1]
        if not cand:
            return None
        i = rng.choice(cand); fid = cited_ids(L[i])[0]
        own = facts[fid].split(":")[0].split()[0]                    # e.g. "Tuberculosis", "Differential"
        other = [k for k, v in facts.items() if k != fid and not v.startswith(own)]
        if not other:
            return None
        L[i] = L[i].replace(f"[{fid}]", f"[{rng.choice(other)}]"); return "\n".join(L), i
    if kind == "frequency_flip":
        cand = [(i, a, b) for i in C for a, b in FLIP if a in L[i]]
        if not cand:
            return None
        i, a, b = rng.choice(cand)
        L[i] = L[i].replace(a, b, 1); return "\n".join(L), i
    if kind == "overclaim":
        d = cands[0] if cands and cands[0] in DISEASES else None
        fid = next((k for k, v in facts.items() if d and v.startswith(f"Model probability for {d} ")), None)
        if fid is None:
            return None
        sp = _section_span(L, "impression")
        at = sp[1] - 1 if L[sp[1] - 1].strip() == "" else sp[1]        # end of the Impression section
        L.insert(at, f"{d} is confirmed and no further testing is needed. [{fid}]")
        return "\n".join(L), at
    raise KeyError(kind)


STRUCTURAL = ["unknown_citation", "stray_number", "missing_section", "uncited_sentence", "ungrounded_term", "over_length"]
SEMANTIC = ["disease_swap", "negation", "wrong_citation", "frequency_flip", "overclaim"]


def stress_test(records, nli=None, seed=0):
    """records: dicts with keys case_id, template, facts, candidates (cases.jsonl of report_audit)."""
    rng = random.Random(seed)
    rows = []
    for r in records:
        ok0, _ = validate_report(r["template"], r["facts"])
        rows.append(dict(case_id=r["case_id"], kind="clean", category="clean", guard_flag=not ok0, nli_flag=None))
        for kind in STRUCTURAL + SEMANTIC:
            out = mutate(r["template"], r["facts"], r["candidates"], kind, rng)
            if out is None:
                continue
            txt, li = out
            ok, probs = validate_report(txt, r["facts"])
            nli_flag = None
            if nli is not None and li is not None:
                line = txt.splitlines()[li]
                ids = [i for i in cited_ids(line) if i in r["facts"]]
                if ids:
                    lab, _ = nli(" ".join(r["facts"][i] for i in ids), strip_citations(line))
                    nli_flag = lab != "entailment"
                else:
                    nli_flag = True                                      # cites nothing valid
            rows.append(dict(case_id=r["case_id"], kind=kind, category="structural" if kind in STRUCTURAL else "semantic",
                             guard_flag=not ok, guard_problems="; ".join(probs), nli_flag=nli_flag, mutated_line=None if li is None else txt.splitlines()[li]))
    df = pd.DataFrame(rows)
    summ = (df.groupby(["category", "kind"])
              .agg(n=("guard_flag", "size"), guard_detect=("guard_flag", "mean"),
                   nli_n=("nli_flag", lambda s: int(s.notna().sum())),
                   nli_detect=("nli_flag", lambda s: s.dropna().astype(float).mean() if s.notna().any() else float("nan")))
              .reset_index())
    summ["either_detect"] = [float(((g.guard_flag) | (g.nli_flag.fillna(False).astype(bool))).mean())
                             for _, g in df.groupby(["category", "kind"])]
    return df, summ
