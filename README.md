# MediGraph-AI

**A Knowledge-Grounded Approach to Explainable Multi-Disease Decision Support in Chest X-Ray Analysis**

Irakam Chandana, S. Vijay Naik, N. V. Krishna Rao — Dept. of CSE (AIML), Chaitanya Bharathi Institute of Technology, Hyderabad

This repository contains the code, notebooks and result files behind the paper. MediGraph-AI chains lung segmentation,
multi-disease classification (Normal, Tuberculosis, Pneumonia, COVID-19), temperature calibration, lung-restricted
Grad-CAM and knowledge-graph-constrained report generation with a two-level hallucination guard.

## Headline results

| | Result |
|---|---|
| Internal test, mean AUROC (3 seeds) | 0.978 ± 0.001 |
| ECE, raw → calibrated | 0.119 → 0.009 |
| TB AUROC, Shenzhen hold-out / Montgomery | 0.899 / 0.868 |
| COVID-19 AUROC, COVIDGR (pre-registered) / Cohen | 0.811 / 0.570 |
| Template reports entailed by cited facts (held-out) | 98.3% |

## Repository layout

```
src/medigraph/      framework: data harmonisation + dedup split, lung U-Net, ConvNeXt-Tiny classifier,
                    masked focal loss, calibration, lung-restricted Grad-CAM, knowledge graph, report agent + guard,
                    Streamlit demo app
scripts/            inference, external evaluation, report audit, guard fault injection, runtime benchmark
notebooks/          Kaggle notebooks used to train and evaluate (two T4 GPUs)
tests/              unit tests and an end-to-end synthetic pipeline test
paper/              LaTeX source and figures of the paper
results/            result files reported in the paper (see below)
models/run/         config and calibration of the seed-42 model (weights: see "Model weights")
```

## Where each result in the paper comes from

| Paper section | Files |
|---|---|
| Table II, internal test (seeds 42 / 7 / 2025) | `results/rerun_partA/`, `results/final/internal_all_runs.csv`, `results/final/summary.json` |
| Backbone comparison (DenseNet-121, EfficientNetV2-S) | `results/rerun_partA/run_log_partA.txt`, `results/rerun_partB/run_log_partB.txt` |
| Table III, external validation | `results/rerun_partA/paper_tables/external.csv`, `results/external_covidgr/`, `results/final/external_all_runs.csv` |
| COVID-19 reporting rule | `results/external_rescore/` |
| Table IV, ablations | `results/rerun_partB/`, `results/final/ablations_paired.csv` |
| Fig. 2 | `paper/make_figures.py` |
| Leakage-controlled split, duplicate audit | `results/harmonised_split.csv`, `results/evidence_check/dedup_audit.json`, `results/evidence_check/near_duplicate_pairs.csv` |
| Grad-CAM lung focus, Fig. 3 | `results/evidence_check/gradcam_lung_focus_recheck.json`, `results/evidence_check/gradcam_gallery__*.png` |
| Table V, report audit | `results/report_audit_v3/` (template), `results/llm_audit/` (development), `results/llm_audit_heldout/` (held-out) |
| Fault injection | `results/guard_stress_v3/` |
| Runtime | `results/benchmark/` |

## Setup

Python 3.10–3.12.

```bash
# Windows
setup_windows.bat
# macOS / Linux
bash setup_mac_linux.sh
```

This creates `.venv`, installs PyTorch (CPU) and `requirements.txt`, and runs the unit tests.

## Model weights

The trained checkpoints are larger than GitHub's file limit and are not stored in the repository.
Download `best.pt` (ConvNeXt-Tiny, seed 42) and `lung_unet.pt` from the
[Releases](../../releases) page and place them as:

```
models/run/best.pt
models/lung_unet.pt
```

## Usage

```bash
# single image
python scripts/infer.py --image data/samples/normal.jpg --model_dir models/run --unet models/lung_unet.pt

# demo app
streamlit run src/medigraph/app/streamlit_app.py
```

Template reports are the default and need no GPU. Optional LLM reports use Ollama (`ollama pull llama3.1:8b`).

## Datasets

Training used five public datasets: COVID-19 Radiography Database, TBX11K, NIH ChestX-ray14, Kermany pediatric
pneumonia and Shenzhen. External tests used Montgomery, the Cohen COVID-19 image collection and COVIDGR-1.0.
The datasets are not redistributed here; download them from their original sources.

## Disclaimer

Research prototype. Not a medical device and not clinically validated; it must not be used for diagnosis.
