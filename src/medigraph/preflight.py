"""Checks that must pass before any GPU training (docs/09_RESEARCH_AUDIT_AND_PLAN.md, section 6).

The follow-up runs of Nov/Dec 2026 silently trained from random init because the ImageNet download failed.
`run_preflight` makes that (and the other preventable confounds) impossible to miss: it raises on any failure.
"""
from __future__ import annotations
import hashlib
import pandas as pd

from .config import get_config
from .model import MediGraphNet, init_signature, weight_file_name

# seed-42 split of the paper model (results/harmonised_split.csv), audited 2026-12-09
REFERENCE_SPLIT_COUNTS = {"train": 20568, "val": 4101, "test": 4042}
REFERENCE_SPLIT_DIGEST = "991de9fe6440c8a15918ea7a2b6508a2ba4db2afb90e65f5ee1adbbce12dbe92"   # split_digest(results/harmonised_split.csv)
CONVNEXT_MIN_LAYER_SCALE = 0.5      # ImageNet ConvNeXt-T: max |gamma| ~ 2; random init: 1e-6


def split_digest(df: pd.DataFrame) -> str:
    """Path-independent fingerprint of a split: SHA-256 over sorted (source, file name, split) triples, so the
    same split mounted under a different Kaggle path gives the same digest."""
    key = (df.source.astype(str) + "|" + df.path.astype(str).str.replace("\\", "/").str.split("/").str[-1]
           + "|" + df.split.astype(str))
    return hashlib.sha256("\n".join(sorted(key)).encode()).hexdigest()


def check_split(df, expect_counts=REFERENCE_SPLIT_COUNTS, expect_digest=REFERENCE_SPLIT_DIGEST):
    counts = df.split.value_counts().to_dict()
    ok = all(counts.get(k) == v for k, v in expect_counts.items())
    dig = split_digest(df)
    ok_d = expect_digest is None or dig == expect_digest
    return dict(name="split identical to the paper model", ok=ok and ok_d, counts=counts, digest=dig,
                detail="" if ok and ok_d else f"expected counts {expect_counts}" + ("" if ok_d else f", digest {expect_digest}"))


def check_init(backbone, weights_dir):
    try:
        m = MediGraphNet(4, 0.4, True, backbone, weights_dir=weights_dir)
    except Exception as e:
        return dict(name=f"ImageNet init {backbone}", ok=False, detail=f"{type(e).__name__}: {e}")
    sig = init_signature(m)
    ok = m.init_info.get("init") == "imagenet"
    if "layer_scale_max" in sig:
        ok = ok and sig["layer_scale_max"] > CONVNEXT_MIN_LAYER_SCALE
    return dict(name=f"ImageNet init {backbone}", ok=ok, detail=f"{weight_file_name(backbone)} {m.init_info.get('sha256', '')[:12]}",
                **sig)


def check_queue(queue):
    from .experiments import config_diff, expected_diff
    rows = []
    for name, kw in queue:
        cfg = get_config(kw.get("preset", "balanced"), seed=kw.get("seed", 42), backbone=kw.get("backbone", "convnext_tiny"),
                         holdout_source=kw.get("holdout", ""), **(kw.get("overrides") or {}))
        got, want = config_diff(cfg), expected_diff(kw)
        rows.append(dict(name=f"single-factor config {name}", ok=got == want, detail=f"changes {got}" if got == want
                         else f"changes {got} but should change only {want}"))
    return rows


def run_preflight(df, queue, weights_dir, expect_digest=REFERENCE_SPLIT_DIGEST, keep_weights=True, log=print):
    """Raise RuntimeError unless every check passes. Returns the list of check results."""
    checks = [check_split(df, expect_digest=expect_digest)]
    for bb in sorted({kw.get("backbone", "convnext_tiny") for _, kw in queue}):
        checks.append(check_init(bb, weights_dir))
    checks += check_queue(queue)
    checks.append(dict(name="checkpoints kept (KEEP_WEIGHTS)", ok=bool(keep_weights), detail=""))
    for c in checks:
        log(f"[preflight] {'PASS' if c['ok'] else 'FAIL'}  {c['name']}  {c.get('detail', '')}")
    bad = [c["name"] for c in checks if not c["ok"]]
    if bad:
        raise RuntimeError("preflight failed -> no GPU time spent: " + "; ".join(bad))
    return checks
