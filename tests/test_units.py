import os, sys, tempfile
import numpy as np, cv2, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src")); sys.path.insert(0, os.path.dirname(__file__))
from synthetic import make_all, fake_xray
from medigraph.config import get_config
from medigraph import data_harmonise as dh
from medigraph.losses import MaskedFocalLoss
from medigraph.imaging import canonical, make_views
from medigraph.gradcam import restrict_to_lungs, lung_focus_ratio, overlay
from medigraph.agent import run_agent
from medigraph.agent.guard import validate_report
from medigraph.kg.seed_data import counts


def test_dedup_and_no_leakage():
    roots = make_all(os.path.join(tempfile.mkdtemp(), "raw"), n=8)
    cfg = get_config(cap_normal={})
    df = dh.build_dataframe(roots, cfg, log=lambda *_: None)
    # planted Kermany copy of a COVID-19-Radiography image must be removed
    assert len(df[df.source == "kermany"]) == 16, "exact duplicate across sources was not dropped"
    df = dh.make_splits(df, cfg)
    assert dh.check_no_leakage(df)
    # nih patients (2 images each) never straddle splits
    nih = df[df.source == "nih"].groupby("patient").split.nunique()
    assert (nih == 1).all()


def test_external_holdout_has_no_overlap():
    roots = make_all(os.path.join(tempfile.mkdtemp(), "raw"), n=8)
    cfg = get_config(cap_normal={}, holdout_source="kermany")
    df = dh.make_splits(dh.build_dataframe(roots, cfg, log=lambda *_: None), cfg, log=lambda *_: None)
    assert (df[df.source == "kermany"].split == "external").all()
    assert not (df[df.source != "kermany"].split == "external").any()
    assert dh.check_no_leakage(df)


def test_masked_loss_ignores_unknown_labels():
    crit = MaskedFocalLoss("masked_focal")
    z = torch.zeros(2, 4); y = torch.tensor([[1., 0, 0, 0], [0, 1, 0, 0]])
    m = torch.tensor([[1., 1, 0, 0], [1, 1, 0, 0]])
    a = float(crit(z, y, m))
    z2 = z.clone(); z2[:, 2:] = 50.0           # wildly wrong on MASKED classes -> must not change the loss
    assert abs(a - float(crit(z2, y, m))) < 1e-6
    naive = float(MaskedFocalLoss("naive_focal")(z2, y, m))
    assert naive > a * 5, "naive loss should be hurt by unknown-as-negative labels"


def test_lung_view_removes_everything_outside_lungs():
    cfg = get_config()
    g, _ = fake_xray("Tuberculosis", 1)
    prob = np.zeros((256, 256), np.float32)
    cv2.ellipse(prob, (85, 128), (40, 85), 0, 0, 360, 1, -1); cv2.ellipse(prob, (171, 128), (40, 85), 0, 0, 360, 1, -1)
    v = make_views(canonical(g), prob, cfg)
    assert v["ok"] and v["lung"][:30, :30].max() == 0      # bright marker in the corner is gone


def test_gradcam_restriction_is_hard():
    cam = np.random.rand(224, 224).astype(np.float32)
    mask = np.zeros((224, 224), np.float32); mask[60:160, 50:170] = 1
    r = restrict_to_lungs(cam, mask)
    assert r[mask < 0.05].max() == 0 and abs(r.max() - 1) < 1e-6
    assert lung_focus_ratio(r, mask) == 1.0
    ov = overlay(np.full((224, 224), 100, np.uint8), r)
    assert (ov[:50, :50] == 100).all(), "pixels outside lungs must stay untinted"


def test_agent_template_is_grounded_and_guard_catches_tampering():
    st = run_agent({"Normal": .05, "Tuberculosis": .8, "Pneumonia": .1, "COVID-19": .1}, ["Night sweats"], use_llm=False)
    assert st["candidates"] == ["Tuberculosis"]
    assert "Upper-lobe cavitation" in st["report"]
    ok, _ = validate_report("Impression\nLikely lung cancer 99 percent.\nEvidence\nx\nDifferentials\nx\nNext steps\nx", st["facts"])
    assert not ok


def test_agent_indeterminate_and_uncertain():
    st = run_agent({"Normal": .2, "Tuberculosis": .2, "Pneumonia": .2, "COVID-19": .2}, [], use_llm=False)
    assert st["candidates"] == [] and st["uncertain"]
    assert "indeterminate" in st["report"].lower()


def test_kg_seed_size_matches_ppt():
    c = counts()
    assert (c["diseases"], c["symptoms"], c["findings"], c["risk_factors"], c["nodes"]) == (4, 11, 8, 8, 31)
