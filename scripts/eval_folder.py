"""External validation on ANY folder laid out as  <root>/<Normal|Tuberculosis|Pneumonia|COVID-19>/*.png
(e.g. an independent dataset you never trained on).  Reports 4-class accuracy / macro-F1 / confusion + lung-focus.
python scripts/eval_folder.py --root path/to/external --model_dir models/run --unet models/lung_unet.pt
"""
import argparse, os, sys, json, glob
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from medigraph.inference import MediGraphPredictor
from medigraph.metrics import global_four_class, per_class_auroc

ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--model_dir", default="models/run")
ap.add_argument("--unet", default="models/lung_unet.pt"); ap.add_argument("--max_per_class", type=int, default=500)
a = ap.parse_args()
pred = MediGraphPredictor(a.model_dir, a.unet); cl = pred.cfg.classes
P, Y, ok = [], [], []
for k, c in enumerate(cl):
    files = sorted(glob.glob(os.path.join(a.root, c, "*")))[:a.max_per_class]
    for f in files:
        r = pred.predict(f, with_cam=False)
        P.append([r["probs"][x] for x in cl]); y = np.zeros(len(cl)); y[k] = 1; Y.append(y); ok.append(r["seg_ok"])
P, Y = np.array(P), np.array(Y)
g = global_four_class(Y, P, cl)
auc = per_class_auroc(Y, P, np.ones_like(Y))
print(json.dumps({"n": len(P), "seg_ok_rate": float(np.mean(ok)), "accuracy": g["accuracy"], "macro_f1": g["macro_f1"],
                  "auroc": dict(zip(cl, map(float, auc))), "confusion": g["confusion"]}, indent=2))
