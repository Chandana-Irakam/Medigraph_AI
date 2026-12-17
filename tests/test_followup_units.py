"""Unit tests for the follow-up work: external loaders + dedup, COVID-19 safeguard evaluation, report audit,
paper tables. Run:  pytest -q tests/test_followup_units.py   (CPU, seconds)"""
import json, os, sys, tempfile
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

from synthetic import make_all, make_external
from medigraph.config import get_config
from medigraph import data_harmonise as dh

CL = ["Normal", "Tuberculosis", "Pneumonia", "COVID-19"]


def _data():
    tmp = tempfile.mkdtemp()
    roots = make_all(os.path.join(tmp, "raw"), n=8)
    ext_roots = make_external(os.path.join(tmp, "ext"), roots["covid_radiography"], n=4)
    return tmp, roots, ext_roots


def test_cohen_label_mapping():
    assert dh.cohen_label("Pneumonia/Viral/COVID-19")[0] == {"COVID-19"}
    assert dh.cohen_label("COVID-19, ARDS")[0] == {"COVID-19"}
    assert dh.cohen_label("No Finding")[0] == {"Normal"}
    assert dh.cohen_label("Pneumonia/Bacterial/Klebsiella")[0] == {"Pneumonia"}
    assert dh.cohen_label("Streptococcus")[0] == {"Pneumonia"}            # old metadata naming
    assert dh.cohen_label("Tuberculosis")[0] == {"Tuberculosis"}
    assert dh.cohen_label("Pneumonia/Lipoid") is None
    assert dh.cohen_label("todo") is None and dh.cohen_label("ARDS") is None
    pos, known = dh.cohen_label("Pneumonia/Viral/COVID-19")
    assert "Pneumonia" in known and "Pneumonia" not in pos                 # Table II convention: COVID -> P = 0


def test_external_discovery_and_dedup():
    tmp, roots, ext_roots = _data()
    mc = dh.discover_montgomery(ext_roots["montgomery"])
    assert len(mc) == 8 and not any("masks" in r["path"] for r in mc)     # mask folder ignored
    co = dh.discover_cohen(ext_roots["cohen"])
    assert len(co) == 4 * 4 + 1                                          # lateral + CT dropped, duplicate still listed
    assert any("anosmia" in r["symptoms"] for r in co)
    found = dh.auto_find_external_roots(os.path.join(tmp, "ext"))
    assert set(found) == {"montgomery", "cohen"} and "mask" not in found["montgomery"]
    cfg = get_config(cap_normal={})
    df = dh.make_splits(dh.build_dataframe(roots, cfg, log=lambda *_: None), cfg)
    ext = dh.build_external_dataframe(ext_roots, df, cfg, log=lambda *_: None)
    assert not ext.path.str.endswith("dup.png").any()                     # duplicate of an internal image removed
    assert (ext.split == "external").all() and set(ext.source) == {"montgomery", "cohen"}
    assert (ext.group < 0).all()


def test_near_duplicate_of():
    rng = np.random.RandomState(0)
    ref = rng.rand(50, 256) > 0.5
    q = ref[:5].copy(); q[:, :7] ^= True                                   # 7 bits flipped -> duplicate
    far = rng.rand(5, 256) > 0.5
    hit = dh.near_duplicate_of(np.vstack([q, far]), ref, 10)
    assert hit[:5].all() and not hit[5:].any()


def _pred_rows():
    rows = []
    def add(src, split, p, lab_c, mask_c, symptoms=""):
        r = dict(source=src, split=split, symptoms=symptoms, seg_ok=True, primary="x")
        for c, v in zip(CL, p):
            r[f"prob_{c}"] = v
            r[f"label_{c}"] = int(c == "COVID-19" and lab_c)
            r[f"mask_{c}"] = int(c == "COVID-19" and mask_c)
        rows.append(r)
    add("cohen", "ext", [.1, .05, .2, .9], 1, 1)            # specific COVID          -> named with and without rule
    add("cohen", "ext", [.1, .05, .63, .58], 1, 1)          # near tie, no symptoms  -> named only without rule
    add("cohen", "ext", [.1, .05, .63, .58], 1, 1, "fever|fatigue|anosmia")   # symptom support rescues it
    add("montgomery", "ext", [.4, .3, .1, .45], 0, 0)      # pre-COVID source, p 0.45-> FP without rule only
    add("montgomery", "ext", [.9, .1, .1, .1], 0, 0)       # clean negative
    return pd.DataFrame(rows)


def test_safeguard_table():
    from medigraph.safeguard_eval import safeguard_table
    t = safeguard_table(_pred_rows()).set_index(["group", "condition"])
    co = t.loc[("ext:cohen", "without rule")]
    assert co.sensitivity == 1.0
    assert abs(t.loc[("ext:cohen", "with rule, no symptoms")].sensitivity - 1 / 3) < 1e-9
    assert abs(t.loc[("ext:cohen", "with rule + note symptoms")].sensitivity - 2 / 3) < 1e-9
    assert t.loc[("ext:montgomery", "without rule")].fpr == 0.5
    assert t.loc[("ext:montgomery", "with rule, no symptoms")].fpr == 0.0
    assert t.loc[("ext:montgomery", "with rule, no symptoms")].mention_rate == 0.5   # still "cannot be excluded"
    from medigraph.agent import graph
    assert graph.COVID_RULE                                                # rule restored afterwards


class _StubLLM:
    model = "stub"
    def __init__(self):
        self.k = 0
    def generate(self, facts):
        self.k += 1
        if self.k % 2:      # good report: restates F1 with citation in all four sections
            return ("Impression\nThe model output is summarised here. [F1]\nEvidence\nSee fact one. [F1]\n"
                    "Differentials\nNone listed. [F1]\nNext steps\nClinician review. [F1]")
        return "Impression\nThis is lung cancer with 87 percent certainty and needs antibiotics right now.\n"


def test_report_audit_with_stub_llm():
    from medigraph.report_audit import make_cases, run_audit, split_sentences, cited_ids
    s = split_sentences("Impression\nA is seen. [F1,F2] B is seen. [F3]\n**Evidence:** C [F4].\nNext steps\n- D. [F5]")
    assert [x[1].split()[0] for x in s] == ["A", "B", "C", "D."] and cited_ids(s[0][1]) == ["F1", "F2"]
    s = split_sentences("Differentials\nDifferential TB versus COVID-19: x. [F3]\n**Next steps:** Test. [F4]")
    assert s == [("Differentials", "Differential TB versus COVID-19: x. [F3]"), ("Next Steps", "Test. [F4]")]
    out = tempfile.mkdtemp()
    S, sent = run_audit(make_cases(None, n=4), out, llm=_StubLLM(), log=lambda *_: None)
    assert S["template_provenance_pass_rate"] == 1.0                   # only the word limit may fail for the template
    assert S["llm_guard_accept_rate"] == 0.5
    assert "ungrounded term" in S["rejection_reasons"] and "numbers not in facts" in S["rejection_reasons"]
    assert {"template", "llm_accepted", "llm_rejected"} <= set(sent.report)
    assert "reviewer_supported_Y_N" in sent.columns
    # resumable: a second call re-uses the cache (the stub would otherwise alternate differently)
    S2, _ = run_audit(make_cases(None, n=4), out, llm=_StubLLM(), log=lambda *_: None)
    assert S2["llm_guard_accept_rate"] == 0.5 and len(open(os.path.join(out, "cases.jsonl")).readlines()) == 4


def test_scenario_cases_without_predictions():
    from medigraph.report_audit import make_cases
    cs = make_cases(None, n=12)
    assert len(cs) == 12 and {c["symptom_mode"] for c in cs} >= {"none", "other"}


def test_paper_tables_from_fake_runs():
    from medigraph.paper_tables import build
    root = tempfile.mkdtemp()
    def run(name, seed=42, ov="{}", holdout="", backbone="convnext_tiny", auc=0.97, ext=0.9):
        d = os.path.join(root, "bundle", name); os.makedirs(os.path.join(d, "eval"))
        s = dict(run=name, backbone=backbone, preset="balanced", seed=seed, overrides=ov, holdout=holdout, val_auroc=auc,
                 test_mean_auroc=auc, test_acc=0.88, test_macro_f1=0.86, test_hamming=0.07, test_ece_cal=0.01,
                 ext_montgomery_mean_auroc=ext, **{f"auroc_{c}": auc for c in CL})
        json.dump(s, open(os.path.join(d, "summary.json"), "w"))
        blk = dict(n=10, mean_auroc=ext, ece_calibrated=0.05, seg_ok_rate=1.0, auroc={c: ext for c in CL},
                   auroc_ci95={c: [ext - .05, ext + .05] for c in CL})
        json.dump({"test": blk}, open(os.path.join(d, "eval", "metrics.json"), "w"))
        json.dump({"montgomery": blk}, open(os.path.join(d, "eval", "external_metrics.json"), "w"))
    run("convnext_tiny_balanced_seed42"); run("convnext_tiny_balanced_seed7", seed=7, auc=0.975)
    run("abl_no_lung_convnext_tiny_balanced", ov='{"lung_mode": "full"}', auc=0.98, ext=0.8)
    run("densenet121_balanced_seed42", backbone="densenet121", auc=0.96)
    out = build([os.path.join(root, "bundle")], os.path.join(root, "tables"), log=lambda *_: None)
    assert "± " in out["seeds"].iloc[-1]["test_mean_auroc"]
    abl = out["ablations"].set_index("variant")
    assert abs(abl.loc["full image (no lung mask)", "d_ext_montgomery_mean_auroc"] + 0.1) < 1e-9
    assert list(out["backbones"].backbone) == ["convnext_tiny", "densenet121"]
    assert "montgomery" in set(out["external"].test_set)
    for f in ["all_runs.csv", "seeds.tex", "ablations.tex", "backbones.tex", "external.tex"]:
        assert os.path.exists(os.path.join(root, "tables", f))
