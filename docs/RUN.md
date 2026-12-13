# AlphaFlow — Setup & Runbook

This guide lists the exact commands to set up and run AlphaFlow from a clean clone (Windows PowerShell or Linux bash).

## 1. Environment Setup (Python 3.11)

> **Windows Note:** On this workstation, `py -3.11` is not registered in the Windows Python Launcher, so `.venv` was created directly from the installed Python 3.11.9 binary (`C:\Users\rajah\AppData\Local\Programs\Python\Python311\python.exe`). On Linux or systems where `py -3.11` is registered, use `python3.11` or `py -3.11`.

```powershell
# Windows PowerShell (if py -3.11 is not registered)
& "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe" -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

```bash
# Linux / macOS
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 2. Stage 1 — Data Ingestion & Sample Generation

```powershell
# Full ingestion (historical CSV + live PSX API, cached to data/cache/)
python -m src.ingestion.pipeline --workers 4

# Offline re-run from disk cache only
python -m src.ingestion.pipeline --offline

# Regenerate frozen data/sample/ (10 stocks + index, ~3 years)
python -m src.ingestion.make_samples
```

## 3. Stage 2 — Training All 7 ML Tasks & Backtest

```powershell
# Train all 7 tasks + walk-forward backtest on full processed data
python -m src.models.train_all --mode full

# Fast offline training on frozen data/sample/ (used by CI and tests)
python -m src.models.train_all --mode sample
```

## 4. Stage 3 — FastAPI Serving & Automated ML Tests

```powershell
# Start FastAPI locally (loads models/<task>/latest.json at startup)
uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --reload

# Interactive Swagger UI: http://127.0.0.1:8000/docs
```

## 5. Linting & Offline Unit + API + Evidently ML Tests

```powershell
ruff check src tests
pytest -v
```
