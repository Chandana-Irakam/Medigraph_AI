@echo off
REM MediGraph-AI one-click local setup (Windows). Run from the project folder in the VS Code terminal:  setup_windows.bat
python -m venv .venv || goto :err
call .venv\Scripts\activate
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu || goto :err
pip install -r requirements.txt || goto :err
pytest -q tests/test_units.py
python scripts/build_kg.py
echo.
echo Setup done. Download best.pt and lung_unet.pt from the GitHub Releases page (see models\README.md), then start the app with:
echo   streamlit run src\medigraph\app\streamlit_app.py
goto :eof
:err
echo Setup failed - see the error above.
