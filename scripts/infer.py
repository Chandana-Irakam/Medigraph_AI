"""Run the full pipeline on one X-ray.
python scripts/infer.py --image xray.png --model_dir models/run --unet models/lung_unet.pt --symptoms "Fever,Night sweats" --out results/demo
"""
import argparse, os, sys, json
import cv2
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from medigraph.inference import MediGraphPredictor
from medigraph.agent import run_agent

ap = argparse.ArgumentParser()
ap.add_argument("--image", required=True); ap.add_argument("--model_dir", default="models/run")
ap.add_argument("--unet", default="models/lung_unet.pt"); ap.add_argument("--symptoms", default="")
ap.add_argument("--out", default="results/demo"); ap.add_argument("--no_llm", action="store_true")
ap.add_argument("--neo4j", action="store_true")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
pred = MediGraphPredictor(a.model_dir, a.unet)
res = pred.predict(a.image)
for c, ov in res["overlays"].items():
    cv2.imwrite(os.path.join(a.out, f"gradcam_{c}.png"), ov[..., ::-1])
cv2.imwrite(os.path.join(a.out, "input_clahe.png"), res["canvas"])
st = run_agent(res["probs"], [s.strip() for s in a.symptoms.split(",") if s.strip()], res["seg_ok"], res["lung_focus"],
               use_llm=not a.no_llm, prefer_neo4j=a.neo4j, cand_thr=pred.cfg.candidate_threshold)
open(os.path.join(a.out, "report.txt"), "w").write(st["report"])
json.dump({"probs": res["probs"], "lung_focus": res["lung_focus"], "seg_ok": res["seg_ok"], "candidates": st["candidates"],
           "uncertain": st["uncertain"], "report_source": st["report_source"], "guard_problems": st["validation"]},
          open(os.path.join(a.out, "result.json"), "w"), indent=2)
print(st["report"]); print("\nsaved to", a.out)
