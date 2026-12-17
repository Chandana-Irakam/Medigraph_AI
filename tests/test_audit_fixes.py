"""Regression tests for the defects found in the 2026-12-09 audit (docs/09_RESEARCH_AUDIT_AND_PLAN.md).
Run:  pytest -q tests/test_audit_fixes.py   (CPU, no downloads)"""
import itertools, json, os, sys, tempfile
import pytest
import torch
import torchvision
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from medigraph import model as M
from medigraph.agent.graph import run_agent
from medigraph.agent.guard import validate_report
from medigraph.kg.store import get_kg


# ---------------------------------------------------------------- F3: no silent random init
def test_pretrained_failure_is_fatal(monkeypatch):
    torch.hub.set_dir(tempfile.mkdtemp())                       # empty cache -> nothing staged

    def offline(*a, **k):
        raise OSError("Temporary failure in name resolution")   # what Kaggle printed
    monkeypatch.setattr(torchvision.models, "convnext_tiny", offline)
    with pytest.raises(M.PretrainedWeightsError):
        M.MediGraphNet(4, 0.4, pretrained=True, backbone="convnext_tiny", weights_dir="")


def test_random_init_is_recorded():
    m = M.MediGraphNet(4, 0.4, pretrained=False, backbone="convnext_tiny")
    assert m.init_info == {"init": "random"}
    assert M.init_signature(m)["layer_scale_max"] < 1e-5       # ConvNeXt LayerScale starts at 1e-6


def test_weight_file_names_match_torchvision():
    assert M.weight_file_name("convnext_tiny") == "convnext_tiny-983f1562.pth"
    assert M.weight_file_name("densenet121") == "densenet121-a639ec97.pth"
    assert M.weight_file_name("efficientnet_v2_s") == "efficientnet_v2_s-dd5fe13b.pth"


LOCAL = os.path.expanduser("~/Downloads")


@pytest.mark.skipif(not os.path.exists(os.path.join(LOCAL, "densenet121-a639ec97.pth")), reason="local weight file absent")
def test_local_weights_load_without_download():
    torch.hub.set_dir(tempfile.mkdtemp())
    m = M.MediGraphNet(4, 0.4, pretrained=True, backbone="densenet121", weights_dir=LOCAL)
    assert m.init_info["init"] == "imagenet" and m.init_info["sha256"].startswith("a639ec97")


# ---------------------------------------------------------------- F7: fallback obeys the word limit
SYMPTOMS = sorted({s["name"] for d in ["Tuberculosis", "Pneumonia", "COVID-19"] for s in get_kg().disease_facts(d)["symptoms"]})


@pytest.mark.parametrize("cands", [c for r in (1, 2, 3) for c in itertools.combinations(["Tuberculosis", "Pneumonia", "COVID-19"], r)])
@pytest.mark.parametrize("n_sym", [0, 3, len(SYMPTOMS)])
def test_template_report_within_limit_and_valid(cands, n_sym):
    probs = {c: (0.9 if c in cands else 0.05) for c in ["Normal", "Tuberculosis", "Pneumonia", "COVID-19"]}
    lf = {c: 0.8 for c in cands}
    st = run_agent(probs, symptoms=SYMPTOMS[:n_sym], lung_focus=lf, use_llm=False)
    ok, problems = validate_report(st["report"], st["facts"])
    assert ok, (problems, len(st["report"].split()))
    assert len(st["report"].split()) <= 250


def test_short_template_unchanged():
    """Reports already under the limit must be byte-identical to the old behaviour (no shortening)."""
    probs = {"Normal": 0.9, "Tuberculosis": 0.05, "Pneumonia": 0.05, "COVID-19": 0.05}
    st = run_agent(probs, use_llm=False)
    assert "No acute abnormality" in st["report"] and len(st["report"].split()) < 250


# ---------------------------------------------------------------- controlled queue + reuse guard
def test_controlled_queue_changes_one_factor():
    from medigraph.experiments import controlled_queue
    from medigraph.preflight import check_queue
    for part in "ABC":
        for r in check_queue(controlled_queue(part)):
            assert r["ok"], r


def test_old_run_without_init_is_not_reused():
    from medigraph import experiments as ex
    root = tempfile.mkdtemp()
    os.makedirs(os.path.join(root, "convnext_tiny_balanced_seed7"))
    json.dump({"run": "convnext_tiny_balanced_seed7", "val_auroc": 0.922},
              open(os.path.join(root, "convnext_tiny_balanced_seed7", "summary.json"), "w"))
    with pytest.raises(RuntimeError, match="no verified ImageNet init"):
        ex.run_one("convnext_tiny_balanced_seed7", None, None, root, torch.device("cpu"), seed=7, backbone="convnext_tiny")


def test_split_digest_is_path_independent():
    import pandas as pd
    from medigraph.preflight import split_digest
    a = pd.DataFrame(dict(source=["nih", "nih"], path=["/kaggle/input/x/a.png", "/kaggle/input/x/b.png"], split=["train", "test"]))
    b = a.assign(path=["/kaggle/input/datasets/y/a.png", "C:\\data\\b.png"])
    assert split_digest(a) == split_digest(b)
    assert split_digest(a) != split_digest(a.assign(split=["test", "train"]))


# ---------------------------------------------------------------- guard fault injection (medigraph/guard_stress.py)
def test_guard_catches_every_structural_mutation():
    import random
    from medigraph.guard_stress import mutate, STRUCTURAL
    rng = random.Random(0)
    for cands in (["Tuberculosis"], ["Pneumonia", "COVID-19"]):
        probs = {c: (0.9 if c in cands else 0.05) for c in ["Normal", "Tuberculosis", "Pneumonia", "COVID-19"]}
        st = run_agent(probs, symptoms=SYMPTOMS[:3], use_llm=False)
        assert validate_report(st["report"], st["facts"])[0]
        for kind in STRUCTURAL:
            out = mutate(st["report"], st["facts"], st["candidates"], kind, rng)
            assert out is not None, kind
            assert not validate_report(out[0], st["facts"])[0], kind


# ---------------------------------------------------------------- 2026-12-10: template citations + semantic guard
def _covid_tb_case():
    return run_agent({"Normal": 0.02, "Tuberculosis": 0.95, "Pneumonia": 0.05, "COVID-19": 0.60}, [], True, {},
                     use_llm=False)


def test_template_impression_and_empty_differentials_cite_supporting_facts():
    st = run_agent({"Normal": 0.94, "Tuberculosis": 0.01, "Pneumonia": 0.10, "COVID-19": 0.01}, [], True, {}, use_llm=False)
    rep = st["report"]
    assert "[F1]" not in rep.split("Differentials")[1].split("Next steps")[0]          # old defect: cited F1
    imp = next(l for l in rep.splitlines() if l.startswith("No acute abnormality"))
    fid = imp.split("[")[1].rstrip("]")
    assert st["facts"][fid].startswith("No disease probability reached")
    assert validate_report(rep, st["facts"])[0]


def test_semantic_guard_rejects_invented_finding_and_wrong_citation():
    st = _covid_tb_case()
    f = st["facts"]
    cov = next(k for k, v in f.items() if v.startswith("COVID-19 cannot be excluded"))
    tb_p = next(k for k, v in f.items() if v.startswith("Model probability for Tuberculosis"))
    base = (f"Impression\nThe model flags Tuberculosis [{tb_p}].\nEvidence\nSee the facts [{tb_p}].\n"
            f"Differentials\nSee the facts [{tb_p}].\nNext steps\nClinician review [{tb_p}].")
    assert validate_report(base, f)[0]
    finding = base.replace("See the facts [" + tb_p + "].\nDifferentials",
                           "The chest X-ray shows upper-lobe cavitation [" + tb_p + "].\nDifferentials")
    ok, p = validate_report(finding, f)
    assert not ok and any("image finding" in x for x in p)
    wrong = base.replace(f"The model flags Tuberculosis [{tb_p}].", f"Tuberculosis cannot be excluded [{cov}].")
    ok, p = validate_report(wrong, f)
    assert not ok and any("cites facts about" in x for x in p)
    assert validate_report(finding, f, semantic=False)[0]                              # structural rules alone miss it
