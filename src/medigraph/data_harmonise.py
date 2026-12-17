"""Harmonise five public CXR datasets into ONE csv with a label_<class> and mask_<class> column per class.

label = 0/1 (only meaningful where mask == 1)       mask = 1 known, 0 unknown (ignored by the loss)

Leakage protection (the main reason merged-dataset papers report inflated accuracy):
  * near-duplicate detection with a 256-bit dHash across ALL sources (COVID-19 Radiography re-uses
    Kermany/RSNA images!) -> near-identical images (<= dedup_hamming bits apart, same labels) reduced to one copy
  * patient-level grouping where an ID exists (NIH, Kermany)
  * group-aware, source+class-stratified split (StratifiedGroupKFold)
"""
from __future__ import annotations
import os, re, glob
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
import pandas as pd

from .config import CLASSES

IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
SOURCE_ORDER = ["covid_radiography", "kermany", "shenzhen", "tbx11k", "nih"]


# ------------------------------------------------------------------ helpers
def _row(path, source, patient, pos=None, known=None, classes=CLASSES):
    """pos: set of positive classes; known: set of classes with a known label (others masked)."""
    pos, known = set(pos or []), set(known or [])
    r = {"path": str(path), "source": source, "patient": patient}
    for c in classes:
        r[f"mask_{c}"] = int(c in known)
        r[f"label_{c}"] = int(c in pos)
    return r


def _walk_images(root):
    for dp, dn, fn in os.walk(root):
        if "__MACOSX" in dp:
            continue
        for f in fn:
            if f.lower().endswith(IMG_EXT) and not f.startswith("._"):
                yield os.path.join(dp, f)


# ------------------------------------------------------------------ per-source discovery
def discover_covid_radiography(root, include_lung_opacity=False):
    rows = []
    for p in _walk_images(root):
        parts = [x.lower().replace("_", " ") for x in p.replace("\\", "/").split("/")]
        if "images" not in parts:
            continue                                  # skip masks/
        folder = parts[parts.index("images") - 1]
        if folder == "covid":
            rows.append(_row(p, "covid_radiography", None, {"COVID-19"}, {"Normal", "Pneumonia", "COVID-19"}))
        elif folder == "normal":
            rows.append(_row(p, "covid_radiography", None, {"Normal"}, {"Normal", "Pneumonia", "COVID-19"}))
        elif folder == "viral pneumonia":
            rows.append(_row(p, "covid_radiography", None, {"Pneumonia"}, {"Normal", "Pneumonia", "COVID-19"}))
        elif folder == "lung opacity" and include_lung_opacity:
            rows.append(_row(p, "covid_radiography", None, {"Pneumonia"}, {"Normal", "Pneumonia", "COVID-19"}))
    return rows


def discover_kermany(root):
    rows = []
    for p in _walk_images(root):
        parts = p.replace("\\", "/").split("/")
        up = [x.upper() for x in parts]
        if "NORMAL" in up:
            pos = {"Normal"}
        elif "PNEUMONIA" in up:
            pos = {"Pneumonia"}
        else:
            continue
        m = re.match(r"(person\d+)_", os.path.basename(p), re.I)
        pid = m.group(1).lower() if m else None
        rows.append(_row(p, "kermany", pid, pos, {"Normal", "Pneumonia"}))
    return rows


def discover_shenzhen(root):
    rows = []
    for p in _walk_images(root):
        m = re.match(r"CHNCXR_(\d+)_([01])\.png$", os.path.basename(p), re.I)
        if not m:
            continue
        pos = {"Tuberculosis"} if m.group(2) == "1" else {"Normal"}
        rows.append(_row(p, "shenzhen", f"sz{m.group(1)}", pos, {"Normal", "Tuberculosis"}))
    return rows


def discover_tbx11k(root):
    """folders health / sick / tb. 'sick' = other lung disease: Normal=0 and TB=0 are both known."""
    rows = []
    for p in _walk_images(root):
        parts = [x.lower() for x in p.replace("\\", "/").split("/")]
        if "health" in parts or "healthy" in parts:
            pos = {"Normal"}
        elif "tb" in parts:
            pos = {"Tuberculosis"}
        elif "sick" in parts:
            pos = set()
        else:
            continue
        rows.append(_row(p, "tbx11k", None, pos, {"Normal", "Tuberculosis"}))
    return rows


def discover_nih(root):
    csvs = glob.glob(os.path.join(root, "**", "Data_Entry_2017*.csv"), recursive=True)
    if not csvs:
        return []
    df = pd.read_csv(csvs[0])
    where = {os.path.basename(p): p for p in _walk_images(root)}
    rows = []
    for _, r in df.iterrows():
        fn = r["Image Index"]
        if fn not in where:
            continue
        labs = str(r["Finding Labels"]).split("|")
        if labs == ["No Finding"]:
            pos = {"Normal"}
        elif "Pneumonia" in labs:
            pos = {"Pneumonia"}
        else:
            continue
        rows.append(_row(where[fn], "nih", f"nih{r['Patient ID']}", pos, {"Normal", "Pneumonia"}))
    return rows


# ------------------------------------------------------------------ external-only test sets (never used for training)
EXTERNAL_SOURCES = ["montgomery", "cohen"]


def discover_montgomery(root):
    """Montgomery County TB set (NLM): MCUCXR_<id>_<0|1>.png, 1 = TB. Mask folders are skipped."""
    rows = []
    for p in _walk_images(root):
        if any("mask" in x.lower() for x in p.replace("\\", "/").split("/")[:-1]):
            continue
        m = re.match(r"MCUCXR_(\d+)_([01])\.png$", os.path.basename(p), re.I)
        if not m:
            continue
        pos = {"Tuberculosis"} if m.group(2) == "1" else {"Normal"}
        rows.append(_row(p, "montgomery", f"mc{m.group(1)}", pos, {"Normal", "Tuberculosis"}))
    return rows


# keyword -> symptom phrase understood by agent.graph.normalise_symptoms (exploratory: free-text clinical notes)
NOTE_SYMPTOMS = {"fever": "fever", "febrile": "fever", "pyrexia": "fever", "cough": "cough", "sputum": "sputum",
                 "dyspnea": "dyspnea", "dyspnoea": "dyspnea", "shortness of breath": "shortness of breath",
                 "breathless": "breathlessness", "myalgia": "myalgia", "fatigue": "fatigue", "malaise": "fatigue",
                 "anosmia": "anosmia", "loss of smell": "loss of smell", "loss of taste": "loss of taste",
                 "ageusia": "loss of taste", "chest pain": "chest pain", "night sweat": "night sweats",
                 "weight loss": "weight loss", "hemoptysis": "hemoptysis", "haemoptysis": "haemoptysis"}
_COHEN_PNEUMONIA_OLD = ("sars", "mers", "streptococcus", "pneumocystis", "klebsiella", "legionella", "chlamydophila",
                        "e.coli", "staphylococcus", "mycoplasma", "influenza", "varicella", "herpes", "nocardia")
_COHEN_VIEWS = ("pa", "ap", "ap supine", "ap semi erect", "ap erect")


def _note_symptoms(text):
    t = str(text or "").lower()
    out = []
    for k, v in NOTE_SYMPTOMS.items():
        if k in t and v not in out:
            out.append(v)
    return "|".join(out)


def cohen_label(finding):
    """Cohen COVID-19 image collection 'finding' -> (positive set, known set) or None (skip).
    Follows the training convention of Table II: COVID-19 images carry Pneumonia = 0."""
    f = str(finding or "").strip().lower()
    if not f or f in ("todo", "unknown", "nan"):
        return None
    if "covid" in f:
        return {"COVID-19"}, {"Normal", "Pneumonia", "COVID-19"}
    if "no finding" in f:
        return {"Normal"}, {"Normal", "Pneumonia", "COVID-19"}
    if "tuberculosis" in f or "mycobacterium" in f:
        return {"Tuberculosis"}, {"Normal", "Tuberculosis"}
    if "lipoid" in f:                         # non-infectious: not in the label space
        return None
    if "pneumonia" in f or any(f.startswith(x) or f"/{x}" in f for x in _COHEN_PNEUMONIA_OLD):
        return {"Pneumonia"}, {"Normal", "Pneumonia", "COVID-19"}
    return None                               # ARDS alone, etc.


def discover_cohen(root):
    """ieee8023/covid-chestxray-dataset (Cohen et al.): metadata.csv + images/. Frontal X-rays only."""
    metas = [p for p in glob.glob(os.path.join(root, "**", "metadata.csv"), recursive=True)]
    rows = []
    for mp in metas:
        md = pd.read_csv(mp)
        if not {"finding", "filename"} <= set(md.columns):
            continue
        where = {os.path.basename(p): p for p in _walk_images(os.path.dirname(mp))}
        for _, r in md.iterrows():
            if "modality" in md.columns and str(r["modality"]).strip().lower() not in ("x-ray", "xray"):
                continue
            if "view" in md.columns and str(r["view"]).strip().lower() not in _COHEN_VIEWS:
                continue
            lab = cohen_label(r["finding"])
            p = where.get(str(r["filename"]))
            if lab is None or p is None:
                continue
            row = _row(p, "cohen", f"cohen{r.get('patientid', '')}", lab[0], lab[1])
            row["finding_raw"] = str(r["finding"])
            row["symptoms"] = _note_symptoms(r.get("clinical_notes", ""))
            rows.append(row)
        if rows:
            break
    return rows


def auto_find_external_roots(base="/kaggle/input"):
    roots, mc_best = {}, 0
    for dp, dn, fn in os.walk(base):
        if "__MACOSX" in dp or "mask" in dp.lower():
            continue
        n_mc = sum(f.startswith("MCUCXR_") and f.lower().endswith(".png") for f in fn)
        if n_mc > mc_best:
            roots["montgomery"], mc_best = dp, n_mc
        if "cohen" not in roots and "metadata.csv" in fn:
            try:
                cols = set(pd.read_csv(os.path.join(dp, "metadata.csv"), nrows=1).columns)
            except Exception:
                cols = set()
            if {"finding", "filename"} <= cols:
                roots["cohen"] = dp
    return roots


def near_duplicate_of(H_query: np.ndarray, H_ref: np.ndarray, max_hamming=10) -> np.ndarray:
    """bool per query row: True if some reference hash is within `max_hamming` bits (pigeonhole multi-index)."""
    bounds = np.linspace(0, 256, max_hamming + 2).astype(int)
    hit = np.zeros(len(H_query), bool)
    for s in range(max_hamming + 1):
        a, b = bounds[s], bounds[s + 1]
        w = 1 << np.arange(b - a, dtype=np.int64)
        kr, kq = H_ref[:, a:b].dot(w), H_query[:, a:b].dot(w)
        buckets = {}
        for j, k in enumerate(kr):
            buckets.setdefault(int(k), []).append(j)
        for i, k in enumerate(kq):
            if hit[i]:
                continue
            cand = buckets.get(int(k))
            if cand and (np.count_nonzero(H_ref[cand[:400]] != H_query[i], axis=1) <= max_hamming).any():
                hit[i] = True
    return hit


def build_external_dataframe(roots: dict, internal_df: pd.DataFrame, cfg, log=print, hash_cache=None) -> pd.DataFrame:
    """External-only test sets. Images that are near-duplicates of ANY internal image (train/val/test of the main
    split) are removed, so the external numbers are not inflated by images the model has seen
    (the COVID-19 Radiography Database re-uses parts of the Cohen collection)."""
    fns = {"montgomery": discover_montgomery, "cohen": discover_cohen}
    rows = []
    for src in EXTERNAL_SOURCES:
        if not roots.get(src):
            log(f"[external] {src}: NOT PROVIDED -> skipped")
            continue
        r = fns[src](roots[src])
        log(f"[external] {src:12s}: {len(r):5d} usable images   ({roots[src]})")
        rows += r
    if not rows:
        return pd.DataFrame()
    ext = pd.DataFrame(rows)
    for c in ("finding_raw", "symptoms"):
        ext[c] = ext[c].fillna("") if c in ext else ""
    ext["primary"] = ext.apply(lambda r: _primary(r, cfg.classes), axis=1)
    H_int = _hashes(internal_df["path"].tolist(), cache_path=hash_cache, log=log)
    H_ext = _hashes(ext["path"].tolist(), cache_path=None, log=log)
    dup = near_duplicate_of(H_ext, H_int, cfg.dedup_hamming)
    for src in ext.source.unique():
        s = (ext.source == src).values
        log(f"[external] {src}: removing {int(dup[s].sum())} images that duplicate internal images")
    ext = ext[~dup].reset_index(drop=True)
    ext["group"] = -1 - np.arange(len(ext))
    ext["split"] = "external"
    ext["id"] = np.arange(len(ext))
    return ext


def auto_find_roots(base="/kaggle/input"):
    """Locate each dataset below `base` by its characteristic structure."""
    roots, shenzhen_best = {}, 0
    for dp, dn, fn in os.walk(base):
        if "__MACOSX" in dp:
            continue
        low = [d.lower() for d in dn]
        if "covid_radiography" not in roots and "viral pneumonia" in [d.lower().replace("_", " ") for d in dn]:
            roots["covid_radiography"] = dp
        if "kermany" not in roots and "normal" in low and "pneumonia" in low and \
                os.path.basename(dp).lower() in ("train", "test", "val"):
            roots["kermany"] = os.path.dirname(dp)
        if "nih" not in roots and any(f.startswith("Data_Entry_2017") for f in fn):
            roots["nih"] = dp
        n_sz = sum(f.startswith("CHNCXR_") and f.lower().endswith(".png") for f in fn)
        if n_sz > shenzhen_best and "tbx" not in dp.lower():   # TBX11K copies hold a few stray CHNCXR files:
            roots["shenzhen"], shenzhen_best = dp, n_sz          # take the folder with the MOST Shenzhen images
        if "tbx11k" not in roots and {"health", "sick", "tb"} <= set(low):
            roots["tbx11k"] = dp
    return roots


# ------------------------------------------------------------------ dHash / duplicate groups
def dhash256(path) -> np.ndarray:
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if g is None:
        return np.zeros(256, bool)
    h, w = g.shape
    g = g[int(.04 * h):int(.96 * h), int(.04 * w):int(.96 * w)]   # ignore borders / frames
    g = cv2.resize(g, (17, 16), interpolation=cv2.INTER_AREA).astype(np.float32)
    return (g[:, 1:] > g[:, :-1]).reshape(-1)


class _UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def _hashes(paths, threads=16, cache_path=None, log=print):
    """dHash of every path; cached on disk (path -> hash) so a re-run in the same session is instant."""
    known = {}
    if cache_path and os.path.exists(cache_path):
        z = np.load(cache_path, allow_pickle=True)
        known = dict(zip(z["paths"].tolist(), z["H"]))
    todo = [p for p in paths if p not in known]
    if todo:
        log(f"[dedup] hashing {len(todo)} images ({threads} threads)")
        with ThreadPoolExecutor(threads) as ex:
            for p, h in zip(todo, ex.map(dhash256, todo, chunksize=64)):
                known[p] = h
        if cache_path:
            np.savez(cache_path, paths=np.array(list(known.keys()), dtype=object), H=np.stack(list(known.values())))
    return np.stack([known[p] for p in paths])


def assign_groups(df: pd.DataFrame, max_hamming=10, threads=16, log=print, cache_path=None, pairs_out=None):
    """Adds columns `group` and drops exact duplicates. Returns new df.
    pairs_out: optional list; every near-duplicate pair found is appended as (i, j, hamming, labels_consistent) with
    positional indices into the INPUT df (used by the evidence audit; behaviour is unchanged)."""
    H = _hashes(df["path"].tolist(), threads, cache_path, log)
    n = len(df)
    uf = _UF(n)
    # patient-level groups
    for _, idx in df.groupby(["source", "patient"], dropna=True).groups.items():
        idx = list(idx)
        for j in idx[1:]:
            uf.union(df.index.get_loc(idx[0]), df.index.get_loc(j))
    # multi-index hashing (pigeonhole): distance <= 10 over 256 bits => one of 11 segments identical
    bounds = np.linspace(0, 256, 12).astype(int)
    mask_cols = [c for c in df.columns if c.startswith("mask_")]
    lab_cols = [c.replace("mask_", "label_") for c in mask_cols]
    M, L = df[mask_cols].values, df[lab_cols].values
    drop = set()
    for s in range(11):
        seg = H[:, bounds[s]:bounds[s + 1]]
        keys = seg.dot(1 << np.arange(seg.shape[1], dtype=np.int64))
        buckets = {}
        for i, k in enumerate(keys):
            buckets.setdefault(int(k), []).append(i)
        for b in buckets.values():
            if len(b) < 2:
                continue
            b = b[:400]                                    # blank-image buckets
            for a in range(len(b)):
                for c in range(a + 1, len(b)):
                    i, j = b[a], b[c]
                    d = int((H[i] != H[j]).sum())
                    if d <= max_hamming:
                        uf.union(i, j)
                        # same image (re-encoded / resized / re-compressed): keep only the copy with more known labels
                        both = (M[i] & M[j]).astype(bool)
                        consistent = bool((L[i][both] == L[j][both]).all())
                        if consistent:
                            drop.add(j if M[i].sum() >= M[j].sum() else i)
                        if pairs_out is not None:
                            pairs_out.append((i, j, d, consistent))
    df = df.copy()
    df["group"] = [uf.find(i) for i in range(n)]
    if drop:
        log(f"[dedup] dropping {len(drop)} exact duplicate images")
        df = df.drop(df.index[sorted(drop)]).reset_index(drop=True)
    return df


# ------------------------------------------------------------------ build + split
def _primary(r, classes):
    pos = [c for c in classes if r[f"label_{c}"] == 1]
    return pos[0] if pos else "other"


# image counts of the public Kaggle copies used in this project (guard against partially mounted inputs)
EXPECTED_COUNTS = {"covid_radiography": 15153, "kermany": 5856, "shenzhen": 662, "tbx11k": 8400, "nih": 61792}


def _stable_discover(fn, root, src, log, tries=12, wait=20):
    """Kaggle mounts /kaggle/input lazily: an early os.walk can miss whole folders. Re-scan until the count stops
    changing AND reaches the expected size (or tries run out)."""
    import time
    prev = None
    if not str(root).replace("\\", "/").startswith("/kaggle"):      # lazy mounts only exist on Kaggle
        return fn(root)
    for t in range(tries):
        r = fn(root)
        exp = EXPECTED_COUNTS.get(src)
        if prev is not None and len(r) == len(prev) and (not exp or len(r) >= 0.98 * exp):
            return r
        if t:
            log(f"[harmonise] {src}: {len(r)} images so far (mount still filling) -> re-scan in {wait}s")
            time.sleep(wait)
        prev = r
    return prev


def discover_and_cap(roots: dict, cfg, log=print) -> pd.DataFrame:
    """Discovery + per-source Normal caps: everything build_dataframe does BEFORE duplicate removal."""
    rng = np.random.RandomState(cfg.seed)
    fns = {
        "covid_radiography": lambda r: discover_covid_radiography(r, cfg.include_lung_opacity_as_pneumonia),
        "kermany": discover_kermany, "shenzhen": discover_shenzhen,
        "tbx11k": discover_tbx11k, "nih": discover_nih,
    }
    rows = []
    for src in SOURCE_ORDER:
        root = roots.get(src)
        if not root:
            log(f"[harmonise] {src}: NOT PROVIDED -> skipped")
            continue
        r = _stable_discover(fns[src], root, src, log)
        log(f"[harmonise] {src:18s}: {len(r):6d} usable images   ({root})")
        exp = EXPECTED_COUNTS.get(src) if str(root).startswith("/kaggle") else None
        if exp and len(r) < 0.98 * exp:
            raise RuntimeError(f"{src}: found {len(r)} images, expected ~{exp}. The Kaggle input mount is incomplete "
                               f"(lazy loading) -> re-run this cell / restart the session.")
        rows += r
    if not rows:
        raise RuntimeError("No images discovered. Check dataset paths.")
    df = pd.DataFrame(rows)
    df["primary"] = df.apply(lambda r: _primary(r, cfg.classes), axis=1)

    # cap Normal per source so Normal does not swamp the disease classes
    keep = np.ones(len(df), bool)
    for src, cap in (cfg.cap_normal or {}).items():
        idx = np.where((df.source == src) & (df.primary == "Normal"))[0]
        if cap and len(idx) > cap:
            keep[rng.choice(idx, len(idx) - cap, replace=False)] = False
    df = df[keep].reset_index(drop=True)
    log(f"[harmonise] after Normal caps: {len(df)} images")
    return df


def build_dataframe(roots: dict, cfg, log=print, hash_cache=None) -> pd.DataFrame:
    df = discover_and_cap(roots, cfg, log)
    df = assign_groups(df, cfg.dedup_hamming, log=log, cache_path=hash_cache)
    df["primary"] = df.apply(lambda r: _primary(r, cfg.classes), axis=1)
    df["id"] = np.arange(len(df))
    return df


def make_splits(df: pd.DataFrame, cfg, log=print) -> pd.DataFrame:
    from sklearn.model_selection import StratifiedGroupKFold
    df = df.copy()
    df["split"] = ""
    if cfg.holdout_source:
        ext_groups = set(df.loc[df.source == cfg.holdout_source, "group"])
        leak = (df.source != cfg.holdout_source) & df.group.isin(ext_groups)
        log(f"[split] external hold-out '{cfg.holdout_source}': removing {int(leak.sum())} duplicate-linked internal images")
        df = df[~leak].copy()
        df.loc[df.source == cfg.holdout_source, "split"] = "external"
    pool = df[df.split == ""]
    strata = (pool.source + "|" + pool.primary).values
    sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=cfg.seed)
    tr_idx, te_idx = next(sgkf.split(pool, strata, pool.group.values))
    df.loc[pool.index[te_idx], "split"] = "test"
    rest = pool.iloc[tr_idx]
    sgkf2 = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=cfg.seed + 1)
    tr2, va2 = next(sgkf2.split(rest, (rest.source + "|" + rest.primary).values, rest.group.values))
    df.loc[rest.index[va2], "split"] = "val"
    df.loc[rest.index[tr2], "split"] = "train"
    return df.reset_index(drop=True)


def check_no_leakage(df: pd.DataFrame):
    """Raises if any duplicate/patient group spans two splits."""
    g = df.groupby("group")["split"].nunique()
    bad = g[g > 1]
    if len(bad):
        raise AssertionError(f"{len(bad)} groups span more than one split -> data leakage!")
    return True


def summary_table(df: pd.DataFrame, classes=CLASSES) -> pd.DataFrame:
    return df.pivot_table(index=["source", "primary"], columns="split", values="id", aggfunc="count", fill_value=0)
