"""Report evaluation (paper Sec. VI "Report evaluation"): guard rejection rate, rejection reasons, citation coverage,
and an automatic sentence-level entailment check (NLI) of every report sentence against the facts it cites.

Per case the agent builds its numbered facts and the deterministic template; the LLM (Ollama) then writes a report
from the same facts and the guard accepts or rejects it. Everything is cached in <out>/cases.jsonl, so an interrupted
run resumes where it stopped.

Outputs (in <out>):
  cases.jsonl          raw per-case record (facts, template, LLM text, guard verdict, latency)
  sentences.csv        one row per report sentence, with NLI label and BLANK columns for the clinician
  summary.json / .tex  aggregate numbers for the paper
  reports.md           every case (facts + LLM report + guard verdict + template) for manual reading

NLI is an automatic proxy for entailment, NOT a clinical judgement; the clinician columns in sentences.csv are
what turns this into the expert review the paper promises.
"""
from __future__ import annotations
import json, os, re, time
from collections import Counter
import numpy as np
import pandas as pd

from .agent.guard import validate_report, REQUIRED_SECTIONS
from .agent.graph import build_graph
from .kg import get_kg
from .kg.seed_data import SEED

CLASSES = ["Normal", "Tuberculosis", "Pneumonia", "COVID-19"]
FREQ_ORDER = {"very_common": 0, "common": 1, "occasional": 2, "uncommon": 3}


# --------------------------------------------------------------------------- cases
def _top_symptoms(disease, k=3):
    s = sorted([(FREQ_ORDER[f], a) for d, a, f in SEED["presents_with"] if d == disease])
    return [a for _, a in s[:k]]


def make_cases(pred: pd.DataFrame | None, n=50, seed=0) -> list[dict]:
    """Stratified sample of real predictions (per true class), each with one symptom scenario:
    none / consistent with the true class / consistent with a different disease."""
    rng = np.random.RandomState(seed)
    cases = []
    if pred is not None and len(pred):
        pred = pred.reset_index(drop=True).copy()

        def truth(r):
            if r.get("primary") in CLASSES:
                return r["primary"]
            pos = [c for c in CLASSES if r.get(f"mask_{c}", 0) == 1 and r.get(f"label_{c}", 0) == 1]
            return pos[0] if pos else "other"
        pred["truth"] = pred.apply(truth, axis=1)
        cls = [c for c in CLASSES if (pred.truth == c).any()]
        per = int(np.ceil(n / max(len(cls), 1)))
        for c in cls:
            sub = pred[pred.truth == c]
            take = sub.sample(min(per, len(sub)), random_state=seed)
            for ix, r in take.iterrows():
                cases.append(dict(case_id=f"{r.get('split', 'x')}:{r.get('source', 'x')}:{r.get('id', ix)}",
                                  truth=c, source=str(r.get("source", "")), seg_ok=bool(r.get("seg_ok", True)),
                                  probs={k: round(float(r[f"prob_{k}"]), 4) for k in CLASSES}))
        cases = cases[:n]
    else:                                                                      # no predictions available: scenarios
        for i in range(n):
            c = CLASSES[i % 4]
            p = rng.uniform(0.01, 0.25, 4)
            p[CLASSES.index(c)] = rng.uniform(0.35, 0.97)
            if rng.rand() < 0.25:                                              # ambiguous second class
                p[rng.randint(4)] = rng.uniform(0.3, 0.7)
            cases.append(dict(case_id=f"scenario:{i}", truth=c, source="scenario", seg_ok=bool(rng.rand() > 0.05),
                              probs={k: round(float(v), 4) for k, v in zip(CLASSES, p)}))
    for i, cs in enumerate(cases):
        mode = ["none", "consistent", "other"][i % 3]
        if mode == "consistent" and cs["truth"] != "Normal":
            cs["symptoms"] = _top_symptoms(cs["truth"])
        elif mode == "other":
            other = [d for d in CLASSES[1:] if d != cs["truth"]]
            cs["symptoms"] = _top_symptoms(other[i % len(other)])
        else:
            mode, cs["symptoms"] = "none", []
        cs["symptom_mode"] = mode
    return cases


# --------------------------------------------------------------------------- sentences
_HDR = re.compile(r"^[#*\s]*(impression|evidence|differentials?|next steps?)\s*\**\s*(?::\s*\**|$)\s*", re.I)


def split_sentences(report: str, with_line=False):
    """[(section, sentence_with_citations)] ; headers removed, citations kept attached to their sentence."""
    out, sec, lines = [], "", []
    for ln, line in enumerate(report.splitlines()):
        line = line.strip().lstrip("-•* ").strip()
        if not line:
            continue
        m = _HDR.match(line)
        if m:
            sec = m.group(1).title()
            line = line[m.end():].strip()
            if not line:
                continue
        for s in re.split(r"(?<=[.!?\]])\s+(?=[A-Z])", line):
            s = s.strip()
            if not s:
                continue
            if out and s.startswith("[") and out[-1][0] == sec:            # stray citation: attach to previous
                out[-1] = (sec, out[-1][1] + " " + s)
            else:
                out.append((sec, s)); lines.append(ln)
    return list(zip(out, lines)) if with_line else out


def cited_ids(sentence):
    return re.findall(r"F\d+", " ".join(re.findall(r"\[([^\]]*)\]", sentence)))


def strip_citations(sentence):
    return re.sub(r"\s*\[[^\]]*\]", "", sentence).strip()


class NLI:
    """Sentence-level entailment with an off-the-shelf MNLI cross-encoder (CPU is fine)."""

    def __init__(self, model="cross-encoder/nli-deberta-v3-base"):
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        import torch
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model)
        self.m = AutoModelForSequenceClassification.from_pretrained(model).eval()
        self.labels = {i: l.lower() for i, l in self.m.config.id2label.items()}
        self.name = model

    def __call__(self, premise, hypothesis):
        with self.torch.no_grad():
            x = self.tok(premise, hypothesis, return_tensors="pt", truncation=True, max_length=512)
            p = self.m(**x).logits.softmax(-1)[0].tolist()
        d = {self.labels[i]: float(v) for i, v in enumerate(p)}
        return max(d, key=d.get), d.get("entailment", 0.0)


# --------------------------------------------------------------------------- run
def _problem_kind(p):
    for k in ("missing section", "longer than", "unknown facts", "no fact citations", "numbers not in facts",
              "ungrounded term", "without citation", "LLM error"):
        if k in p:
            return k
    return "other"


def run_audit(cases, out_dir, llm=None, nli=None, log=print):
    os.makedirs(out_dir, exist_ok=True)
    cache_p = os.path.join(out_dir, "cases.jsonl")
    done = {}
    if os.path.exists(cache_p):
        for line in open(cache_p, encoding="utf-8"):
            r = json.loads(line)
            done[r["case_id"]] = r
    runner = build_graph(get_kg(False), None)
    with open(cache_p, "a", encoding="utf-8") as fh:
        for k, cs in enumerate(cases):
            if cs["case_id"] in done and (llm is None or done[cs["case_id"]].get("llm_text") is not None):
                continue
            st = runner(dict(probs=cs["probs"], symptoms=cs["symptoms"], seg_ok=cs["seg_ok"], lung_focus={}))
            rec = dict(cs, candidates=st["candidates"], uncertain=st["uncertain"], facts=st["facts"], template=st["report"])
            rec["template_ok"], rec["template_problems"] = validate_report(st["report"], st["facts"])
            rec["llm_text"] = rec["llm_ok"] = rec["llm_problems"] = rec["llm_seconds"] = None
            if llm is not None:
                t0 = time.time()
                try:
                    rec["llm_text"] = llm.generate(st["facts"])
                    rec["llm_ok"], rec["llm_problems"] = validate_report(rec["llm_text"], st["facts"])
                except Exception as e:
                    rec["llm_ok"], rec["llm_problems"] = False, [f"LLM error: {type(e).__name__}: {e}"]
                rec["llm_seconds"] = round(time.time() - t0, 2)
                log(f"[audit] {k + 1}/{len(cases)} {cs['case_id']}: guard {'ACCEPT' if rec['llm_ok'] else 'REJECT'} "
                    f"({rec['llm_seconds']} s) {'' if rec['llm_ok'] else rec['llm_problems']}")
            done[cs["case_id"]] = rec
            fh.write(json.dumps(rec) + "\n"); fh.flush()
    recs = [done[c["case_id"]] for c in cases if c["case_id"] in done]
    return summarise(recs, out_dir, nli, log)


def _sentence_rows(rec, kind, text, nli):
    rows = []
    sents = split_sentences(text or "", with_line=True)
    for k, ((sec, s), ln) in enumerate(sents):
        ids, inherited = cited_ids(s), False
        if not ids:            # citation scope = rest of the line (as in the guard): inherit the next citation on it
            nxt = next((cited_ids(t) for (_, t), l2 in sents[k + 1:] if l2 == ln and cited_ids(t)), [])
            ids, inherited = nxt, bool(nxt)
        valid = [i for i in ids if i in rec["facts"]]
        premise = " ".join(rec["facts"][i] for i in valid)
        lab, pe = (None, None)
        if nli is not None and valid:
            lab, pe = nli(premise, strip_citations(s))
        rows.append(dict(case_id=rec["case_id"], report=kind, guard_ok=rec["llm_ok"] if kind.startswith("llm") else rec["template_ok"],
                         section=sec, sentence=strip_citations(s), cited=",".join(ids), n_cited=len(ids),
                         citation_inherited=inherited,
                         unknown_cited=",".join(i for i in ids if i not in rec["facts"]), cited_facts=premise,
                         nli_label=lab, nli_entail_prob=None if pe is None else round(pe, 4),
                         reviewer_supported_Y_N="", reviewer_clinically_correct_Y_N="", reviewer_comment=""))
    return rows


def summarise(recs, out_dir, nli=None, log=print):
    rows = []
    for r in recs:
        rows += _sentence_rows(r, "template", r["template"], nli)
        if r.get("llm_text") is not None:
            rows += _sentence_rows(r, "llm_accepted" if r["llm_ok"] else "llm_rejected", r["llm_text"], nli)
    sent = pd.DataFrame(rows)
    sent.to_csv(os.path.join(out_dir, "sentences.csv"), index=False)

    S = dict(n_cases=len(recs), nli_model=getattr(nli, "name", None))
    if recs:
        S["template_guard_pass_rate"] = float(np.mean([r["template_ok"] for r in recs]))
        # provenance-only view: the 250-word limit is a style rule written for the LLM, the template is not bound by it
        S["template_provenance_pass_rate"] = float(np.mean([all("longer than" in p for p in r["template_problems"])
                                                            for r in recs]))
        S["template_over_length_share"] = float(np.mean([any("longer than" in p for p in r["template_problems"])
                                                         for r in recs]))
    llm_recs = [r for r in recs if r.get("llm_text") is not None]
    if llm_recs:
        acc = [bool(r["llm_ok"]) for r in llm_recs]
        S.update(n_llm=len(llm_recs), llm_guard_accept_rate=float(np.mean(acc)),
                 llm_guard_reject_rate=1 - float(np.mean(acc)),
                 llm_seconds_mean=float(np.mean([r["llm_seconds"] for r in llm_recs])),
                 llm_seconds_median=float(np.median([r["llm_seconds"] for r in llm_recs])),
                 rejection_reasons=dict(Counter(k for r in llm_recs if not r["llm_ok"]
                                                for k in {_problem_kind(p) for p in (r["llm_problems"] or [])})),
                 llm_words_mean=float(np.mean([len(r["llm_text"].split()) for r in llm_recs])))
    if len(sent):
        per = {}
        for kind, g in sent.groupby("report"):
            d = dict(n_sentences=int(len(g)), cited_share=float((g.n_cited > 0).mean()),
                     unknown_citation_share=float((g.unknown_cited.fillna("") != "").mean()))
            if g.nli_label.notna().any():
                h = g[g.nli_label.notna()]
                d.update(nli_entailment_share=float((h.nli_label == "entailment").mean()),
                         nli_contradiction_share=float((h.nli_label == "contradiction").mean()),
                         nli_neutral_share=float((h.nli_label == "neutral").mean()))
                # unsupported = uncited, citing an unknown fact, or not entailed by its cited facts
                uns = (g.n_cited == 0) | (g.unknown_cited.fillna("") != "") | (g.nli_label.fillna("x") != "entailment")
                d["unsupported_sentence_share"] = float(uns.mean())
            per[kind] = d
        S["per_report_type"] = per
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(S, f, indent=2)
    _write_tex(S, os.path.join(out_dir, "summary.tex"))
    _write_md(recs, os.path.join(out_dir, "reports.md"))
    log(json.dumps(S, indent=2))
    return S, sent


def _write_tex(S, path):
    lines = [r"\begin{tabular}{lrrrr}", r"\hline", r"Report & Sentences & Cited & Entailed (NLI) & Unsupported \\", r"\hline"]
    for k, d in (S.get("per_report_type") or {}).items():
        f = lambda v: "--" if v is None else f"{100 * v:.1f}\\%"
        lines.append(f"{k.replace('_', ' ')} & {d['n_sentences']} & {f(d.get('cited_share'))} & "
                     f"{f(d.get('nli_entailment_share'))} & {f(d.get('unsupported_sentence_share'))} \\\\")
    lines += [r"\hline", r"\end{tabular}"]
    if "llm_guard_reject_rate" in S:
        lines.append(f"% guard rejection rate: {100 * S['llm_guard_reject_rate']:.1f}% of {S['n_llm']} LLM reports; "
                     f"reasons: {S['rejection_reasons']}")
    open(path, "w").write("\n".join(lines) + "\n")


def _write_md(recs, path):
    with open(path, "w", encoding="utf-8") as f:
        f.write("# MediGraph-AI report audit\n\n")
        for r in recs:
            f.write(f"## {r['case_id']}  (truth: {r['truth']}, symptoms: {r['symptom_mode']} {r['symptoms']})\n\n")
            f.write("Probabilities: " + ", ".join(f"{k} {v:.2f}" for k, v in r["probs"].items()) +
                    f" | candidates: {r['candidates']}\n\n<details><summary>Facts</summary>\n\n")
            f.write("\n".join(f"- **{k}**: {v}" for k, v in r["facts"].items()) + "\n\n</details>\n\n")
            if r.get("llm_text") is not None:
                f.write(f"**LLM report - guard {'ACCEPTED' if r['llm_ok'] else 'REJECTED: ' + '; '.join(r['llm_problems'])}**"
                        f" ({r['llm_seconds']} s)\n\n```\n{r['llm_text']}\n```\n\n")
            f.write(f"**Template report** (guard {'pass' if r['template_ok'] else 'FAIL'})\n\n```\n{r['template']}\n```\n\n")
