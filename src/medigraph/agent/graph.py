"""Four-node agent (PPT slide 12):  select_candidates -> kg_ground -> consistency_check -> generate_report.
Uses LangGraph when installed; falls back to an identical sequential runner otherwise."""
from __future__ import annotations
from typing import TypedDict, Any

from ..kg import get_kg
from .guard import validate_report
from .llm import OllamaLLM

FREQ_W = {"very_common": 3.0, "common": 2.0, "occasional": 1.0, "uncommon": 0.5}


class AgentState(TypedDict, total=False):
    probs: dict
    symptoms: list
    seg_ok: bool
    lung_focus: dict
    candidates: list
    uncertain: bool
    notes: list
    kg_facts: dict
    consistency: dict
    facts: dict
    report: str
    report_source: str
    validation: list


# --------------------------------------------------------------------------- nodes
_SYN = {"cough": "Persistent cough (>2 weeks)", "persistent cough": "Persistent cough (>2 weeks)",
        "dry cough": "Persistent cough (>2 weeks)", "productive cough": "Productive cough / sputum",
        "sputum": "Productive cough / sputum", "phlegm": "Productive cough / sputum", "fever": "Fever",
        "night sweats": "Night sweats", "weight loss": "Weight loss", "haemoptysis": "Haemoptysis",
        "hemoptysis": "Haemoptysis", "coughing blood": "Haemoptysis", "dyspnoea": "Dyspnoea", "dyspnea": "Dyspnoea",
        "shortness of breath": "Dyspnoea", "breathlessness": "Dyspnoea", "chest pain": "Pleuritic chest pain",
        "pleuritic chest pain": "Pleuritic chest pain", "fatigue": "Fatigue", "tiredness": "Fatigue",
        "loss of smell": "Loss of smell or taste", "loss of taste": "Loss of smell or taste",
        "anosmia": "Loss of smell or taste", "myalgia": "Myalgia", "body ache": "Myalgia", "muscle pain": "Myalgia"}


def normalise_symptoms(items):
    """Map free-text symptoms to the KG's canonical names (case-insensitive, common synonyms); unknown text kept."""
    from ..kg.seed_data import SYMPTOMS
    canon = {c.lower(): c for c in SYMPTOMS}
    out = []
    for x in items:
        k = str(x).strip().lower()
        v = canon.get(k) or _SYN.get(k) or str(x).strip()
        if v and v not in out:
            out.append(v)
    return out


# COVID-19 specificity rule (external test showed COVID-19 over-calling on images from unseen hospitals, because
# every COVID-positive training image comes from a single source). A chest X-ray alone cannot confirm COVID-19
# (RT-PCR is required), so COVID-19 is NAMED as a finding only when the image evidence is clearly specific or the
# patient's symptoms support it in the knowledge graph; otherwise it is reported as "cannot be excluded".
COVID_RULE = dict(min_prob=0.50, margin=0.15, symptom_support=0.50)


def covid_symptom_support(kg, symptoms):
    rep = normalise_symptoms(symptoms or [])
    if not rep:
        return None
    ex = {x["name"]: FREQ_W.get(x["frequency"], 1.0) for x in kg.disease_facts("COVID-19")["symptoms"]}
    return sum(ex[x] for x in rep if x in ex) / (sum(ex.values()) or 1.0)


def make_nodes(kg, llm, cand_thr=0.30, normal_thr=0.50):
    def select_candidates(s: AgentState) -> AgentState:
        p = s["probs"]
        diseases = [c for c in p if c != "Normal" and p[c] >= cand_thr]
        diseases.sort(key=lambda c: -p[c])
        notes = []
        if "COVID-19" in diseases and COVID_RULE:
            pc = p["COVID-19"]
            others = [p[c] for c in diseases if c != "COVID-19"]
            specific = pc >= COVID_RULE["min_prob"] and (not others or pc - max(others) >= COVID_RULE["margin"])
            sup = covid_symptom_support(kg, s.get("symptoms"))
            if not specific and not (sup is not None and sup >= COVID_RULE["symptom_support"]):
                diseases.remove("COVID-19")
                notes.append(f"COVID-19 cannot be excluded (model score {pc:.2f}) but the image evidence is not specific "
                             f"enough to name it; confirm or exclude with RT-PCR / antigen testing.")
        if not diseases and p.get("Normal", 0) >= normal_thr:
            cands = ["Normal"]
        else:
            cands = diseases
        if not cands:
            notes.append("No class reached its decision threshold: result is indeterminate, human review required.")
        top = max(p.values())
        uncertain = (not cands) or (top < 0.60) or (len(diseases) > 1) \
            or any(x.startswith("COVID-19 cannot be excluded") for x in notes)
        if len(diseases) > 1:
            notes.append("More than one disease crossed the threshold (possible overlap or model confusion).")
        if not s.get("seg_ok", True):
            notes.append("Lung segmentation quality check failed; the whole image was used and results are less reliable.")
            uncertain = True
        return {"candidates": cands, "uncertain": uncertain, "notes": notes}

    def kg_ground(s: AgentState) -> AgentState:
        return {"kg_facts": {c: kg.disease_facts(c) for c in s["candidates"]}}

    def consistency_check(s: AgentState) -> AgentState:
        rep = normalise_symptoms(s.get("symptoms") or [])
        if not rep:
            return {"consistency": {"provided": False}}
        expected = {}
        for c, f in s["kg_facts"].items():
            expected[c] = {x["name"]: FREQ_W.get(x["frequency"], 1.0) for x in f["symptoms"]}
        union = set().union(*[set(v) for v in expected.values()]) if expected else set()
        out = {"provided": True, "per_disease": {}, "unexplained": sorted(set(rep) - union)}
        for c, ex in expected.items():
            matched = [x for x in rep if x in ex]
            missing = [n for n, w in ex.items() if w >= 2.0 and n not in rep]
            tot = sum(ex.values()) or 1.0
            out["per_disease"][c] = dict(consistent=matched, expected_but_missing=missing,
                                         support=round(sum(ex[x] for x in matched) / tot, 2))
        # does the symptom profile favour a disease the image did NOT flag?
        alt = []
        for d in ["Tuberculosis", "Pneumonia", "COVID-19"]:
            if d in s["candidates"]:
                continue
            ex = {x["name"]: FREQ_W.get(x["frequency"], 1.0) for x in kg.disease_facts(d)["symptoms"]}
            tot = sum(ex.values()) or 1.0
            sup = sum(ex[x] for x in rep if x in ex) / tot
            if sup >= 0.5:
                alt.append((d, round(sup, 2)))
        out["symptoms_favour_unflagged"] = alt
        return {"consistency": out}

    def generate_report(s: AgentState) -> AgentState:
        facts, n = {}, [0]

        def add(txt):
            n[0] += 1
            facts[f"F{n[0]}"] = txt
            return f"F{n[0]}"
        for c, v in s["probs"].items():
            add(f"Model probability for {c} is {v:.2f} (calibrated).")
        for c, r in (s.get("lung_focus") or {}).items():
            add(f"Grad-CAM evidence for {c}: {r * 100:.0f} percent of raw heatmap energy lies inside the lungs; heatmap shown only inside lungs.")
        for note in s.get("notes", []):
            add(note)
        seen_pairs = set()
        for c, f in s["kg_facts"].items():
            add(f"{c}: {f['description']}.")
            if f["findings"]:
                add(f"{c} typical radiological findings: " + "; ".join(f"{x['name']} ({x['typicality'].replace('_', ' ')})" for x in f["findings"]) + ".")
            if f["symptoms"]:
                add(f"{c} usual symptoms: " + "; ".join(f"{x['name']} ({x['frequency'].replace('_', ' ')})" for x in f["symptoms"]) + ".")
            if f["risk_factors"]:
                add(f"{c} risk factors: " + "; ".join(f["risk_factors"]) + ".")
            for d in f["differentials"]:
                pair = frozenset((c, d["other"]))
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)
                add(f"Differential {c} versus {d['other']}: {d['feature']}")
            add(f"{c} suggested next step: {f['next_step']}")
            add(f"{c} sources: " + "; ".join(x["id"] for x in f["sources"]) + ".")
        cons = s.get("consistency", {})
        if cons.get("provided"):
            for c, d in cons["per_disease"].items():
                add(f"Reported symptoms consistent with {c}: {', '.join(d['consistent']) or 'none'}; expected but not reported: {', '.join(d['expected_but_missing']) or 'none'}.")
            if cons["unexplained"]:
                add("Reported symptoms not explained by the flagged disease: " + ", ".join(cons["unexplained"]) + ".")
            for d, sup in cons["symptoms_favour_unflagged"]:
                add(f"The reported symptom profile also fits {d} (support {sup:.2f}) although the image did not flag it.")
        else:
            add("No patient symptoms were provided, so no symptom consistency check was performed.")
        add("This output is decision support only; a clinician must confirm any diagnosis.")
        # decision facts: state WHY the impression says what it says, so the template's impression and an empty
        # differentials section cite a fact that actually supports them. Appended last, so the numbering of all
        # earlier facts is unchanged.
        p, cands = s["probs"], s["candidates"]
        if cands == ["Normal"]:
            add(f"No disease probability reached the candidate threshold ({cand_thr:.2f}) and the Normal probability "
                f"({p['Normal']:.2f}) is at least {normal_thr:.2f}, so the model flags no acute abnormality.")
        for c in cands:
            if c != "Normal":
                add(f"The model flags {c} as a candidate because its probability ({p[c]:.2f}) is at or above the "
                    f"candidate threshold ({cand_thr:.2f}).")
        if not any(v.startswith("Differential") for v in facts.values()):
            add("No differential diagnosis is listed because no disease was flagged." if all(c == "Normal" for c in cands)
                else "The knowledge graph lists no differential diagnosis for the flagged result.")

        report, src, problems = None, "template", []
        if llm is not None:
            try:
                txt = llm.generate(facts)
                ok, problems = validate_report(txt, facts)
                if ok:
                    report, src = txt, f"llm:{llm.model}"
            except Exception as e:
                problems = [f"LLM error: {type(e).__name__}"]
        if report is None:
            report = template_report(s, facts)
        return {"facts": facts, "report": report, "report_source": src, "validation": problems}

    return select_candidates, kg_ground, consistency_check, generate_report


def _short_form(fact: str) -> str:
    """Label of a fact (text before the first ':'), used when the full template exceeds the word limit.
    It is a verbatim prefix of the fact, so it adds no number or term the fact does not contain."""
    head = fact.split(":", 1)[0].strip()
    return (head if head != fact.strip() else " ".join(fact.split()[:8])).rstrip(".") + "."


def template_report(s: AgentState, facts: dict, max_words: int = 250) -> str:
    """Deterministic fallback: assembles the report ONLY from the facts, citing each (zero hallucination).

    It obeys the same word limit as the LLM report. If the full text is too long, low-priority lines
    are shortened to their fact label (still cited) in a fixed order: differentials, symptom lists, symptom
    consistency, findings, next steps. Impression lines and the disclaimer are never shortened."""
    def ids(pred):
        return [k for k, v in facts.items() if pred(v)]
    cands = s["candidates"]
    prob_ids = ids(lambda v: v.startswith("Model probability"))
    # each entry: [text, fact_id or None, shorten-priority (lower = shortened first; None = never)]
    E = [["Impression", None, None]]
    if cands == ["Normal"]:
        k = ids(lambda v: v.startswith("No disease probability reached"))
        E.append([f"No acute abnormality is flagged by the model. [{','.join(k or prob_ids)}]", None, None])
    elif not cands:
        k = ids(lambda v: v.startswith("No class reached"))
        E.append([f"The result is indeterminate and needs human review. [{','.join(k or prob_ids)}]", None, None])
    else:
        for c in cands:
            k = ids(lambda v, c=c: v.startswith(f"The model flags {c} as a candidate"))
            E.append([f"The model flags {c}. [{','.join(k or prob_ids)}]", None, None])
    decision = lambda v: v.startswith("No disease probability reached") or v.startswith("The model flags ") and " as a candidate because" in v
    for k in ids(lambda v: not decision(v) and (v.startswith("Grad-CAM") or "threshold" in v or "segmentation" in v
                 or "More than one" in v or v.startswith("COVID-19 cannot be excluded"))):
        E.append([f"{facts[k]} [{k}]", k, None])
    E += [["", None, None], ["Evidence", None, None]]
    for c in cands:
        for k in ids(lambda v, c=c: v.startswith(f"{c} typical")):
            E.append([f"{facts[k]} [{k}]", k, 3])
        for k in ids(lambda v, c=c: v.startswith(f"{c} usual")):
            E.append([f"{facts[k]} [{k}]", k, 1])
    for k in ids(lambda v: v.startswith("Reported symptoms") or v.startswith("The reported symptom") or v.startswith("No patient symptoms")):
        E.append([f"{facts[k]} [{k}]", k, 2])
    E += [["", None, None], ["Differentials", None, None]]
    dk = ids(lambda v: v.startswith("Differential"))
    nd = ids(lambda v: v.startswith("No differential diagnosis") or v.startswith("The knowledge graph lists no differential"))
    E += [[f"{facts[k]} [{k}]", k, 0] for k in dk] or [[f"{facts[k]} [{k}]", k, None] for k in nd]
    E += [["", None, None], ["Next steps", None, None]]
    for k in ids(lambda v: "suggested next step" in v):
        E.append([f"{facts[k]} [{k}]", k, 4])
    for k in ids(lambda v: v.startswith("This output")):
        E.append([f"{facts[k]} [{k}]", k, None])

    def text():
        return "\n".join(e[0] for e in E)
    for prio in range(5):
        for e in E:
            if len(text().split()) <= max_words:
                return text()
            if e[2] == prio:
                e[0] = f"{_short_form(facts[e[1]])} [{e[1]}]"
    return text()


# --------------------------------------------------------------------------- wiring
def build_graph(kg=None, llm=None, cand_thr=0.30, normal_thr=0.50):
    kg = kg or get_kg()
    nodes = make_nodes(kg, llm, cand_thr, normal_thr)
    try:
        from langgraph.graph import StateGraph, END
        g = StateGraph(AgentState)
        names = ["select_candidates", "kg_ground", "consistency_check", "generate_report"]
        for nm, fn in zip(names, nodes):
            g.add_node(nm, fn)
        g.set_entry_point(names[0])
        for a, b in zip(names[:-1], names[1:]):
            g.add_edge(a, b)
        g.add_edge(names[-1], END)
        app = g.compile()
        return lambda state: app.invoke(state)
    except ImportError:
        def run(state):
            state = dict(state)
            for fn in nodes:
                state.update(fn(state))
            return state
        return run


def run_agent(probs, symptoms=None, seg_ok=True, lung_focus=None, use_llm=True, prefer_neo4j=False, cand_thr=0.30):
    llm = OllamaLLM() if use_llm else None
    if llm is not None and not llm.available():
        llm = None
    runner = build_graph(get_kg(prefer_neo4j), llm, cand_thr)
    return runner(dict(probs=probs, symptoms=symptoms or [], seg_ok=seg_ok, lung_focus=lung_focus or {}))