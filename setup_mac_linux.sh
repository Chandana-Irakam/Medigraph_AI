#!/usr/bin/env bash
# MediGraph-AI one-click local setup (macOS / Linux):  bash setup_mac_linux.sh
set -e
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pytest -q tests/test_units.py
python scripts/build_kg.py
echo
echo "Setup done. Next:"
echo "  1) download best.pt and lung_unet.pt from the GitHub Releases page (see models/README.md)"
echo "  2) streamlit run src/medigraph/app/streamlit_app.py"
