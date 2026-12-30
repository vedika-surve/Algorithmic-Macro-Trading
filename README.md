# Algorithmic Macro-Trading & Scenario Engine

A local FastAPI + Scikit-Learn (`RidgeCV`) + Chart.js app for forecasting market returns from macroeconomic inputs and logging scenarios to SQLite.

## Project Structure

- `train.py` — Trains the scaler and Ridge model, saving artifacts under `artifacts/`.
- `main.py` — FastAPI backend, SQLite scenario logging, and static dashboard server.
- `index.html` — Single-page dashboard for running scenarios, viewing coefficients, and checking history.
- `macro_finance_data_5k.csv` — Training dataset.
- `requirements.txt` — Python dependencies.
- `.gitignore` — Excludes `.venv/`, `__pycache__/`, `scenarios.db`, and editor files.

## Setup & Run

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
python train.py
python -m uvicorn main:app --reload --port 8000
