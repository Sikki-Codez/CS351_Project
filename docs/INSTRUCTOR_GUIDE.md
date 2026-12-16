# AlphaFlow — Instructor Evaluation, Setup & Run Guide

**Course:** CS351 Artificial Intelligence — Ghulam Ishaq Khan Institute of Engineering Sciences and Technology (GIKI)  
**Instructor:** Dr. Ali Imran Sandhu  
**Domain:** Economics & Finance (Pakistan Stock Exchange — KSE-100)

---

## 1. Team Roles & Contributions

| Member | Role | Core Responsibility |
|---|---|---|
| **Member 1** | Data & Feature Engineer | Raw data ingestion (`PSXDataReader`, `psxdata`, historical CSV merge), OHLCV validation & repair, EDA, and causal financial feature engineering |
| **Member 2** | Predictive ML Engineer | Supervised forecasting models (Regression, Classification, Time Series) and versioned model registry |
| **Member 3** | Analytics & Backtesting Engineer | Unsupervised/pattern models (Clustering, PCA, Association Rules, Recommendation), experiment tracking, and walk-forward trading simulation |
| **Member 4** | MLOps & Full-Stack Engineer | FastAPI REST API, live PSX web dashboard, Prefect pipeline orchestration, Docker / Compose, and GitHub Actions CI/CD automation |

---

## 2. Quick-Start: Running AlphaFlow on Windows & macOS / Linux

Everything runs **100% offline** using the frozen `data/sample/` dataset (no API keys, no GPU required).

### Option A — macOS / Linux (1-Command Demo)

```bash
git clone https://github.com/Sikki-Codez/CS351_Project.git
cd CS351_Project
./run_demo.sh
```

Useful flags:
- `./run_demo.sh --skip-tests` — Fast restart (skips Ruff/Pytest and launches the dashboard immediately).
- `./run_demo.sh --full` — Runs on the full 100-stock PSX dataset (ingests live PSX data if `data/processed/` is absent).
- `./run_demo.sh --docker` — Builds and runs the multi-stage Docker container on port `8000`.
- `./run_demo.sh --port 8080` — Serves the API & Dashboard on a custom port.

What `./run_demo.sh` executes automatically:
1. Creates `.venv` and installs pinned CPU-only dependencies (`requirements.txt`).
2. Runs **Ruff** code quality checks (`ruff check src tests flows`).
3. Runs all **20 offline Pytest tests** (ingestion/validation, all 7 ML tasks, FastAPI endpoints, Prefect flow, and **Evidently** automated ML quality gates).
4. Runs the **Prefect orchestrated pipeline** (`flows/alphaflow_pipeline.py`) to train, gate, and promote all 8 versioned artifacts under `models/<task>/latest.json`.
5. Starts **FastAPI** on `http://127.0.0.1:8000` and opens the dashboard in the browser.

### Option B — Windows (PowerShell)

```powershell
git clone https://github.com/Sikki-Codez/CS351_Project.git
cd CS351_Project

# 1. Create and activate Python 3.11+ virtual environment
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
# (If script execution is restricted in PowerShell, run once for this session:)
# Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

# 2. Install pinned CPU-only dependencies
pip install -r requirements.txt

# 3. Run code quality & 20 offline tests (includes Evidently ML gates)
ruff check src tests flows
$env:ALPHAFLOW_DATA_MODE = "sample"
pytest -v

# 4. Run the Prefect orchestrated pipeline (trains, gates & promotes models)
python -m flows.alphaflow_pipeline --mode sample

# 5. Start FastAPI + Live PSX Investment Dashboard
uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Then open **http://127.0.0.1:8000/** in your browser. *(Tip: On Windows you can also run `./run_demo.sh` inside Git Bash if Git for Windows is installed.)*

### Option C — macOS / Linux (Manual Step-by-Step)

```bash
git clone https://github.com/Sikki-Codez/CS351_Project.git
cd CS351_Project

# 1. Create and activate Python 3.11+ virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install pinned CPU-only dependencies
pip install -r requirements.txt

# 3. Run code quality & 20 offline tests (includes Evidently ML gates)
ruff check src tests flows
ALPHAFLOW_DATA_MODE=sample pytest -v

# 4. Run the Prefect orchestrated pipeline
python -m flows.alphaflow_pipeline --mode sample

# 5. Start FastAPI + Live PSX Investment Dashboard
uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

---

## 3. Stage-by-Stage Runbook (Windows & macOS / Linux)

Once your virtual environment is activated (`.venv\Scripts\Activate.ps1` on Windows or `source .venv/bin/activate` on macOS/Linux), all Python commands are identical across both operating systems:

### Stage 1 — Data Ingestion & Sample Generation
```bash
# Full ingestion (historical CSV + live PSX API, cached to data/cache/)
python -m src.ingestion.pipeline --workers 4

# Offline re-run from disk cache only
python -m src.ingestion.pipeline --offline

# Regenerate frozen data/sample/ (10 stocks + index, ~3 years)
python -m src.ingestion.make_samples
```

### Stage 2 — Training All 7 ML Tasks & Walk-Forward Backtest
```bash
# Fast offline training on frozen data/sample/ (recommended for instant demo & CI)
python -m src.models.train_all --mode sample

# Full training + figure generation on full processed PSX data
python -m src.models.train_all --mode full
```

### Stage 3 — FastAPI Serving & Live Dashboard
```bash
uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --reload
```
- **Live Investment Advisor Dashboard:** `http://127.0.0.1:8000/`
- **Interactive Swagger UI:** `http://127.0.0.1:8000/docs`
- **Health Check:** `http://127.0.0.1:8000/health`

### Stage 4 — Prefect Workflow Orchestration
```bash
# Run the full 6-task orchestrated pipeline once (offline sample mode)
python -m flows.alphaflow_pipeline --mode sample

# Run in full mode with live PSX ingestion + optional Discord notifications
# (Set DISCORD_WEBHOOK_URL in .env to enable Discord alerts)
python -m flows.alphaflow_pipeline --mode full --live

# Serve recurring weekday deployment (Mon-Fri 17:30 PKT / 12:30 UTC)
python -m flows.alphaflow_pipeline --mode full --live --serve
```

### Stage 5 — Docker & Docker Compose (Windows Docker Desktop / macOS / Linux)
```bash
# Build & run standalone FastAPI + Dashboard container
docker build -t alphaflow:latest .
docker run -d --name alphaflow-api -p 8000:8000 alphaflow:latest

# Verify container health
# macOS/Linux: curl http://127.0.0.1:8000/health
# Windows PS:  Invoke-RestMethod http://127.0.0.1:8000/health

# Optional Bonus: Full MLOps stack (FastAPI + Prefect Server + PostgreSQL)
docker compose up --build -d
# FastAPI Dashboard: http://127.0.0.1:8000/
# Prefect UI:        http://127.0.0.1:4200/
```

### Linting & Automated Test Suite
```bash
ruff check src tests flows
pytest -v
```

---

## 4. Live Web Views to Inspect

- **Live PSX Investment Dashboard (`http://127.0.0.1:8000/`):** *(zero-CDN offline HTML/CSS/JS, live PSX prices)*
  - **Where Can You Profit Most Today?** — Select risk comfort (*Safe*, *Balanced*, *Maximum Profit*) and enter a PKR budget to view ML-ranked **Where to Invest** and **Where NOT to Invest Right Now (Avoid)** picks (`POST /invest/plan`).
  - **Pull Live 25 PSX Companies** — Refreshes top actively traded KSE-100 companies directly from PSX (`POST /market/refresh`).
  - **Explore Any Company & Predicted Trend** — Click any company pill or search any PSX ticker (e.g., `EFERT`, `PSO`, `MARI`, `OGDC`) via `GET /company/{symbol}` to inspect live price, style segment, similar peers, and an interactive 5/10/15-day predicted SVG trend chart.
- **Interactive Swagger / OpenAPI Docs (`http://127.0.0.1:8000/docs`):** All 17 REST endpoints (`/health`, `/data/status`, `/symbols`, `/predict/direction`, `/predict/return`, `/predict/direction/batch`, `/forecast/{symbol}`, `/segments/{symbol}`, `/similar-stocks/{symbol}`, `/recommend`, `/rules`, `/signals/top`, `/backtest/summary`, `/company/{symbol}`, `/market/refresh`, `/invest/plan`, `/`).
- **Health Endpoint (`http://127.0.0.1:8000/health`):** Reports service status (`ok` / `degraded`), data mode, loaded model versions, and last data refresh timestamp.

---

## 5. Rubric Mapping — Where to Verify Each CS351 Objective

| CS351 Requirement | Where to Verify in Repository | Verification Command |
|---|---|---|
| **Domain + All 7 ML Tasks** | `src/models/` (`timeseries.py`, `classification.py`, `regression.py`, `clustering.py`, `pca_reduction.py`, `association.py`, `recommendation.py`) | `python -m src.models.train_all --mode sample` |
| **Obj 1: FastAPI Serving** *(JSON, numeric features, CSV upload, live UI)* | `src/api/main.py`, `model_store.py`, `schemas.py`, `logging_config.py`, `src/api/static/` | `pytest -v tests/test_api.py` |
| **Obj 2: GitHub Actions CI/CD** | `.github/workflows/ci.yml`, `train.yml`, `cd.yml` | Inspect GitHub Actions tab |
| **Obj 3: Prefect Orchestration** *(retries + Discord alerts)* | `flows/alphaflow_pipeline.py`, `flows/notifications.py` | `pytest -v tests/test_flows.py` |
| **Obj 4: Automated ML Testing** *(Evidently: integrity, drift, thresholds)* | `tests/test_ml_checks.py` | `pytest -v tests/test_ml_checks.py` |
| **Obj 5: Docker + Bonus Compose** | `Dockerfile` (multi-stage slim, non-root, `/health`), `.dockerignore`, `docker-compose.yml` (API + Prefect + Postgres) | `docker compose up --build -d` |
| **Obj 6: Experiments & Observations** | `experiments/results.csv`, `docs/experiments.md`, `docs/OBSERVATIONS.md`, `docs/DATA_QUALITY_REPORT.md` | Open Markdown / CSV |
| **Deliverable 2: Project Report** *(LaTeX + Markdown with architecture & flow diagrams)* | `docs/PROJECT_REPORT.tex`, `docs/PROJECT_REPORT.md` | Compile `.tex` or view `.md` |
