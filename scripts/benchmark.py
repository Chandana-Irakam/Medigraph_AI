"""Runtime benchmark of the full pipeline on this machine.

python scripts/benchmark.py --images data/samples --repeat 30 --cam_all [--llm]
"""
import argparse, glob, json, os, sys
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from medigraph.inference import MediGraphPredictor
from medigraph.benchmark import benchmark
from medigraph.agent.llm import OllamaLLM

ap = argparse.ArgumentParser()
ap.add_argument("--images", default="data/samples"); ap.add_argument("--repeat", type=int, default=20)
ap.add_argument("--model_dir", default="models/run"); ap.add_argument("--unet", default="models/lung_unet.pt")
ap.add_argument("--llm", action="store_true"); ap.add_argument("--out", default="results/benchmark")
ap.add_argument("--cpu", action="store_true")
ap.add_argument("--cam_all", action="store_true", help="Grad-CAM for all 3 diseases (worst case)")
a = ap.parse_args()
ims = sorted(f for e in ("png", "jpg", "jpeg") for f in glob.glob(os.path.join(a.images, f"*.{e}"))) \
    if os.path.isdir(a.images) else [a.images]
if not ims:
    sys.exit("no images found")
ims = (ims * a.repeat)[:max(a.repeat, len(ims))]
dev = torch.device("cpu") if a.cpu or not torch.cuda.is_available() else torch.device("cuda")
pred = MediGraphPredictor(a.model_dir, a.unet, dev)
llm = OllamaLLM() if a.llm else None
if llm is not None and not llm.available():
    sys.exit("Ollama not running; drop --llm or start it")
df, summ, env = benchmark(pred, ims, llm=llm, cam_all=a.cam_all)
os.makedirs(a.out, exist_ok=True)
tag = ("gpu" if dev.type == "cuda" else "cpu") + ("_camall" if a.cam_all else "")
df.to_csv(os.path.join(a.out, f"timings_{tag}.csv"), index=False)
summ.to_csv(os.path.join(a.out, f"summary_{tag}.csv"))
json.dump(env, open(os.path.join(a.out, f"env_{tag}.json"), "w"), indent=2)
print(json.dumps(env, indent=2)); print(summ)
