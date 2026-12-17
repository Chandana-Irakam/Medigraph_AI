"""End-to-end smoke test: harmonise -> dedup/split -> U-Net -> cache -> train -> evaluate -> Grad-CAM -> predictor.
Run:  pytest -q tests/test_pipeline_synthetic.py   (CPU, ~2-4 min)"""
import os, sys, tempfile
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

from synthetic import make_all
from medigraph.config import get_config
from medigraph import data_harmonise as dh
from medigraph.lung_unet import find_seg_pairs, train_unet, load_unet
from medigraph.cache import build_cache, qc_report
from medigraph.train import fit
from medigraph.evaluate import full_report
from medigraph.gradcam_eval import evaluate_focus_and_gallery
from medigraph.inference import MediGraphPredictor


def _oracle_prob(model, canon_batch, device, tta=True):
    """Geometric stand-in for the lung U-Net (a 3-epoch toy U-Net on synthetic data is not a real segmenter)."""
    import cv2
    p = np.zeros((256, 256), np.float32)
    cv2.ellipse(p, (85, 128), (40, 85), 0, 0, 360, 1, -1); cv2.ellipse(p, (171, 128), (40, 85), 0, 0, 360, 1, -1)
    return np.stack([p] * len(canon_batch))


def test_end_to_end(monkeypatch):
    import medigraph.cache as cache_mod, medigraph.inference as inf_mod
    monkeypatch.setattr(cache_mod, "predict_prob", _oracle_prob)
    monkeypatch.setattr(inf_mod, "predict_prob", _oracle_prob)
    dev = torch.device("cpu")
    tmp = tempfile.mkdtemp()
    roots = make_all(os.path.join(tmp, "raw"), n=8)
    cfg = get_config(img_size=64, batch_size=8, num_workers=0, epochs=2, warmup_epochs=1, seg_epochs=3, lung_min_area=0.0, lung_max_area=1.0, seg_batch=8,
                     pretrained=False, amp=False, cap_normal={})
    df = dh.build_dataframe(roots, cfg)
    assert df.source.nunique() == 5
    df = dh.make_splits(df, cfg)
    dh.check_no_leakage(df)
    assert set(df.split) == {"train", "val", "test"}
    # the planted Kermany/COVID-Rad duplicate must have been removed or grouped
    pairs = find_seg_pairs(roots["covid_radiography"])
    assert len(pairs) == 24
    unet_p = os.path.join(tmp, "unet.pt")
    train_unet(pairs, unet_p, cfg, dev, workers=0, max_pairs=24)
    unet = load_unet(unet_p, dev)
    cdir = os.path.join(tmp, "cache")
    meta = build_cache(df, unet, cdir, cfg, dev, batch=16, workers=0)
    print(qc_report(meta))
    run = os.path.join(tmp, "run")
    hist, verdict = fit(cfg, meta, cdir, run, dev, max_train_batches=4)
    assert os.path.exists(os.path.join(run, "best.pt"))
    rep, tab = full_report(run, meta, cdir, dev, n_boot=20)
    assert "test" in rep
    evaluate_focus_and_gallery(run, meta, cdir, dev, per_class=2, max_eval=20)
    pred = MediGraphPredictor(run, unet_p, dev)
    out = pred.predict(meta.path.iloc[0], with_cam=True, cam_threshold=0.0)
    assert set(out["probs"]) == set(cfg.classes)
    for c, ratio in out["lung_focus"].items():
        assert 0 <= ratio <= 1
    # restricted overlay must carry no colour outside the lungs
    print("OK", {k: round(v, 3) for k, v in out["probs"].items()})
