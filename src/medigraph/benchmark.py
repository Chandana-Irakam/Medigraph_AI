"""Runtime / computational-cost benchmark of the full inference pipeline (paper Sec. VI: "runtime and computational
cost were not benchmarked"). Times every stage of MediGraphPredictor.predict separately, plus the agent.

Stages: preprocess (read + CLAHE) | unet (lung probability) | views (mask clean-up + crop) | classify (ConvNeXt
forward + temperature scaling) | gradcam (all candidates) | agent_template (KG + report, no LLM) | llm (optional).
"""
from __future__ import annotations
import time
import platform
import numpy as np
import pandas as pd
import torch
import cv2

from .imaging import read_gray, canonical, make_views, to_tensor_input
from .lung_unet import predict_prob
from .gradcam import lung_focus_ratio, restrict_to_lungs, cam_to_full, overlay


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def n_params(model) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def time_one(pred, image, run_agent_fn=None, llm=None, symptoms=None, cam_all=False):
    dev, cfg = pred.device, pred.cfg
    t = {}
    s = time.perf_counter()
    gray = image if isinstance(image, np.ndarray) else read_gray(image)
    c512 = canonical(gray)
    t["preprocess"] = time.perf_counter() - s

    s = time.perf_counter()
    c256 = cv2.resize(c512, (256, 256), interpolation=cv2.INTER_AREA)
    prob = predict_prob(pred.unet, c256[None], dev)[0]
    _sync(dev); t["unet"] = time.perf_counter() - s

    s = time.perf_counter()
    v = make_views(c512, prob, cfg)
    t["views"] = time.perf_counter() - s

    s = time.perf_counter()
    use_lung = cfg.lung_mode == "lung_masked"
    x = to_tensor_input(v["lung"] if use_lung else v["full"], cfg.img_size)[None]
    with torch.no_grad():
        z = pred.model(x.to(dev)).float().cpu().numpy()[0]
    p = 1 / (1 + np.exp(-z / pred.T))
    _sync(dev); t["classify"] = time.perf_counter() - s
    probs = {c: float(p[i]) for i, c in enumerate(cfg.classes)}

    s = time.perf_counter()
    cand = [i for i, c in enumerate(cfg.classes) if c != "Normal" and (cam_all or p[i] >= cfg.candidate_threshold)]
    focus = {}
    if cand:
        mask = v["m_lung"] if use_lung else np.ones_like(v["m_full"])
        m_sz = cv2.resize(mask, (cfg.img_size, cfg.img_size), interpolation=cv2.INTER_AREA)
        for i, cam in pred.cam.raw_cams(x, cand).items():
            focus[cfg.classes[i]] = lung_focus_ratio(cam, m_sz)
            cam_in = cv2.resize(restrict_to_lungs(cam, m_sz), (v["lung"].shape[1], v["lung"].shape[0]))
            full = cam_to_full(cam_in, v["bbox"], 512) if (use_lung and v["ok"]) else cv2.resize(cam_in, (512, 512))
            overlay(c512, full)
    _sync(dev); t["gradcam"] = time.perf_counter() - s
    t["n_candidates"] = len(cand)

    if run_agent_fn is not None:
        s = time.perf_counter()
        st = run_agent_fn(probs, symptoms or [], bool(v["ok"]), focus, use_llm=False)
        t["agent_template"] = time.perf_counter() - s
        if llm is not None:
            from .agent.guard import validate_report
            s = time.perf_counter()
            try:
                txt = llm.generate(st["facts"])
                t["llm_guard_ok"] = bool(validate_report(txt, st["facts"])[0])
            except Exception:
                t["llm_guard_ok"] = None
            t["llm"] = time.perf_counter() - s
    t["total_without_llm"] = sum(t[k] for k in ("preprocess", "unet", "views", "classify", "gradcam", "agent_template") if k in t)
    return t


def benchmark(pred, images, warmup=2, with_agent=True, llm=None, symptoms=None, log=print, cam_all=False):
    from .agent import run_agent
    agent = run_agent if with_agent else None
    for im in images[:warmup]:
        time_one(pred, im, agent, None, symptoms, cam_all)
    rows = []
    for k, im in enumerate(images):
        rows.append(time_one(pred, im, agent, llm, symptoms, cam_all))
        if (k + 1) % 10 == 0:
            log(f"[bench] {k + 1}/{len(images)}")
    df = pd.DataFrame(rows)
    num = df.drop(columns=[c for c in ("llm_guard_ok",) if c in df]).astype(float)
    summ = pd.DataFrame({"mean_ms": num.mean() * 1000, "std_ms": num.std() * 1000, "median_ms": num.median() * 1000})
    summ.loc["n_candidates", ["mean_ms", "std_ms", "median_ms"]] = [num.n_candidates.mean(), num.n_candidates.std(), num.n_candidates.median()]
    dev = pred.device
    env = dict(device=str(dev), gpu=torch.cuda.get_device_name(0) if dev.type == "cuda" else None,
               cpu=platform.processor() or platform.machine(), torch=torch.__version__, threads=torch.get_num_threads(),
               n_images=len(images), cam_all_diseases=cam_all, backbone=pred.cfg.backbone, img_size=pred.cfg.img_size,
               params_classifier=n_params(pred.model), params_unet=n_params(pred.unet))
    return df, summ.round(2), env
