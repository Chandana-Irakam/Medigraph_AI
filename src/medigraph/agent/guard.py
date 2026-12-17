"""Hallucination guard: the LLM may only restate numbered facts. Anything else is rejected and the
deterministic template report (built from the same facts) is used instead."""
import re

REQUIRED_SECTIONS = ["Impression", "Evidence", "Differentials", "Next steps"]
# clinical terms the LLM must not introduce on its own
WATCH_TERMS = ["cancer", "carcinoma", "malignan", "pneumothorax", "lymphoma", "emphysema", "asthma", "sarcoid",
               "heart failure", "cardiomegaly", "edema", "oedema", "fibrosis", "embol", "abscess", "mesothelioma",
               "influenza", "antibiotic", "mg", "dose", "prescribe", "steroid", "remdesivir", "isoniazid", "rifampicin"]


def _norm_numbers(text):
    text = re.sub(r"\[[^\]]*\]", " ", text)          # citations are not numbers
    return set(re.findall(r"\d+(?:\.\d+)?", text))


DISEASES = {"Tuberculosis": r"tuberculosis|\bTB\b", "Pneumonia": r"pneumonia", "COVID-19": r"covid"}
# The system never detects radiological findings (the KG only lists what is TYPICAL for a disease), so any sentence
# that says this patient's image shows / contains a finding is unsupported by construction.
FINDING_CLAIMS = [
    r"\b(the|this|patient'?s?)\s+(chest\s+)?(x-?ray|radiograph|image|film|cxr)\b[^.\[]*?\b(shows?|showing|demonstrates?|reveals?|displays?)\b",
    r"\b(present|seen|visible|noted|observed)\s+(in|on)\s+(this|the)\s+(case|image|x-?ray|radiograph|patient|film)\b",
    r"\bwhich (is|are) present\b",
    r"\b(radiological|radiographic|x-?ray|imaging|chest x-?ray)\s+findings\s+(are|were)\s+consistent with\b",
    r"\bfindings\s+(are|were)\s+(present|seen|observed|noted)\b",
]
_HDR = re.compile(r"^[#*\s]*(impression|evidence|differentials?|next steps?)\s*\**\s*(?::\s*\**|$)\s*", re.I)
_NEG = re.compile(r"\b(not|no|low|unlikely|less likely|excluded?|rule[sd]? out|0\.0\d)\b", re.I)


def _sentences(report):
    """[(section, sentence)] with citations kept."""
    out, sec = [], ""
    for line in report.splitlines():
        line = line.strip().lstrip("-*• ").strip()
        m = _HDR.match(line)
        if m:
            sec, line = m.group(1).lower(), line[m.end():].strip()
        for t in re.split(r"(?<=[.!?\]])\s+(?=[A-Z])", line):
            if t.strip():
                out.append((sec, t.strip()))
    return out


def semantic_problems(report: str, facts: dict):
    """Meaning checks the structural rules cannot do. Candidates are read from the facts: the agent adds a
    '<Disease>: <description>' fact for every disease it flags."""
    cands = {d for d in DISEASES if any(v.startswith(f"{d}: ") for v in facts.values())}
    sym_fit = {d for d in DISEASES if any(v.startswith(f"The reported symptom profile also fits {d}") for v in facts.values())}
    not_excl = {d for d in DISEASES if any(v.startswith(f"{d} cannot be excluded") for v in facts.values())}
    problems = []
    for sec, sent in _sentences(report):
        plain = re.sub(r"\s*\[[^\]]*\]", "", sent)
        if any(re.search(p, plain, re.I) for p in FINDING_CLAIMS):
            problems.append(f"claims an image finding the system does not detect: '{plain[:80]}'")
        for d, pat in DISEASES.items():
            if re.search(rf"({pat})[^.]*?\bcannot be (excluded|ruled out)", plain, re.I) and d not in cands | not_excl:
                problems.append(f"says {d} cannot be excluded, but no fact says so: '{plain[:80]}'")
        # citation must be about the disease the sentence is about (one disease named, cited facts name only others)
        ids = re.findall(r"F\d+", " ".join(re.findall(r"\[([^\]]*)\]", sent)))
        named1 = [d for d, pat in DISEASES.items() if re.search(pat, plain, re.I)]
        cited_txt = " ".join(facts.get(i, "") for i in ids)
        cited_d = {d for d, pat in DISEASES.items() if re.search(pat, cited_txt, re.I)}
        if len(named1) == 1 and ids and cited_d and named1[0] not in cited_d:
            problems.append(f"sentence about {named1[0]} cites facts about {sorted(cited_d)} only: '{plain[:80]}'")
        if sec == "impression":
            named = {d for d, pat in DISEASES.items() if re.search(pat, plain, re.I)}
            extra = named - cands - not_excl - sym_fit
            if extra and not _NEG.search(plain) and not re.search(r"probabilit|score", plain, re.I):
                problems.append(f"impression names {sorted(extra)}, which the model did not flag: '{plain[:80]}'")
    return problems


def validate_report(report: str, facts: dict, max_words: int = 250, semantic: bool = True):
    """facts: {'F1': 'sentence', ...}.  Returns (ok, [problems])."""
    problems = []
    for sec in REQUIRED_SECTIONS:
        if sec.lower() not in report.lower():
            problems.append(f"missing section '{sec}'")
    if len(report.split()) > max_words:
        problems.append("report longer than limit")
    cited = set(re.findall(r"F\d+", " ".join(re.findall(r"\[([^\]]*)\]", report))))
    bad = [c for c in cited if c not in facts]
    if bad:
        problems.append(f"cites unknown facts {bad}")
    if not cited:
        problems.append("no fact citations")
    allowed_numbers = set()
    for t in facts.values():
        allowed_numbers |= _norm_numbers(t)
        allowed_numbers |= {str(int(float(n))) for n in _norm_numbers(t) if float(n).is_integer()}
    stray = [n for n in _norm_numbers(report) if n not in allowed_numbers]
    if stray:
        problems.append(f"numbers not in facts: {stray}")
    facts_blob = " ".join(facts.values()).lower()
    for t in WATCH_TERMS:
        if t in report.lower() and t not in facts_blob:
            problems.append(f"introduces ungrounded term '{t}'")
    # every non-header sentence should carry a citation
    body = [l.strip() for l in report.splitlines() if l.strip() and not any(l.strip().lower().startswith(s.lower()) and len(l.strip()) < 25 for s in REQUIRED_SECTIONS)]
    uncited = [l for l in body if len(l.split()) > 6 and "[" not in l]
    if uncited:
        problems.append(f"{len(uncited)} line(s) without citation")
    if semantic:
        problems += semantic_problems(report, facts)
    return (not problems), problems
