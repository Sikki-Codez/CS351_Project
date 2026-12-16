# AlphaFlow

**End-to-End Machine Learning Deployment & MLOps Pipeline for the Pakistan Stock Exchange (KSE-100)**

> **Course:** CS351 Artificial Intelligence — Ghulam Ishaq Khan Institute of Engineering Sciences and Technology (GIKI)  
> **Domain:** Economics & Finance  
> **Instructor:** Dr. Ali Imran Sandhu

> **Academic Disclaimer:** AlphaFlow is an academic decision-support and MLOps engineering project, **not financial advice**. Equity markets exhibit near-random-walk behavior; historical and backtested results do not guarantee future performance.

---

## Prerequisites

- **Python:** 3.11 or higher
- **Git:** To clone the repository
- **Docker & Docker Compose** *(optional)*: Only required if running containerized deployments
- **Hardware:** 100% CPU-only (no GPU or external API keys required for offline mode)

---

## Quick Start: How to Set Up and Run

Everything runs **100% offline** out of the box using the frozen `data/sample/` dataset (10 KSE-100 bellwether stocks + KSE-100 index).

### Option 1 — macOS / Linux (One-Command Demo)

```bash
git clone https://github.com/Sikki-Codez/CS351_Project.git
cd CS351_Project
./run_demo.sh
```

`./run_demo.sh` automatically creates `.venv`, installs dependencies, runs `ruff` linting and all 20 `pytest` tests (including Evidently ML quality gates), executes the Prefect training pipeline, launches FastAPI on port `8000`, and opens the dashboard in your browser.

Useful flags:
- `./run_demo.sh --skip-tests` — Fast restart without re-running tests
- `./run_demo.sh --full` — Run on the full 100-stock PSX dataset (ingests live PSX data if `data/processed/` is missing)
- `./run_demo.sh --docker` — Build and run inside Docker instead of a local `.venv`
- `./run_demo.sh --port 8080` — Serve on a custom port

### Option 2 — Windows (PowerShell)

```powershell
# 1. Clone the repository
git clone https://github.com/Sikki-Codez/CS351_Project.git
cd CS351_Project

# 2. Create and activate a Python 3.11+ virtual environment
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
# If PowerShell blocks script activation, run:
# Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

# 3. Install pinned CPU-only dependencies
pip install -r requirements.txt

# 4. Run the Prefect orchestrated pipeline (trains, gates & promotes models)
$env:ALPHAFLOW_DATA_MODE = "sample"
python -m flows.alphaflow_pipeline --mode sample

# 5. Start the FastAPI server and dashboard
uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

*(Windows tip: If you have Git Bash installed, you can also run `./run_demo.sh` directly.)*

### Option 3 — macOS / Linux (Manual Step-by-Step)

```bash
# 1. Clone the repository
git clone https://github.com/Sikki-Codez/CS351_Project.git
cd CS351_Project

# 2. Create and activate a Python 3.11+ virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 3. Install pinned CPU-only dependencies
pip install -r requirements.txt

# 4. Run the Prefect orchestrated pipeline (trains, gates & promotes models)
ALPHAFLOW_DATA_MODE=sample python -m flows.alphaflow_pipeline --mode sample

# 5. Start the FastAPI server and dashboard
uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

### Accessing the Running Application

Once `uvicorn` is running, open your browser to:
- **Live PSX Investment Dashboard:** `http://127.0.0.1:8000/`
- **Interactive API Docs (Swagger UI):** `http://127.0.0.1:8000/docs`
- **Health Check Endpoint:** `http://127.0.0.1:8000/health`

---

## Running Full PSX Data Ingestion & Training (Optional)

To fetch live end-of-day data for all 100 KSE-100 constituents from PSX (`dps.psx.com.pk`) and train on the complete historical dataset:

```bash
# 1. Ingest live PSX stock histories + merge historical KSE-100 CSV
python -m src.ingestion.pipeline --workers 4

# 2. Train all 7 ML task families + walk-forward backtest + generate figures
python -m src.models.train_all --mode full

# 3. Launch the server in full mode
# macOS/Linux:
ALPHAFLOW_DATA_MODE=full uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

```powershell
# Windows PowerShell (Step 3):
$env:ALPHAFLOW_DATA_MODE = "full"
uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

To run Prefect on a recurring weekday schedule (Mon–Fri at 17:30 PKT / 12:30 UTC):
```bash
python -m flows.alphaflow_pipeline --mode full --live --serve
```
*(Optional: Copy `.env.example` to `.env` and set `DISCORD_WEBHOOK_URL` to receive pipeline Discord alerts.)*

---

## Running with Docker & Docker Compose

Works identically on Docker Desktop (Windows / macOS) and Linux:

```bash
# Standalone FastAPI + Dashboard container (pre-trained sample models)
docker build -t alphaflow:latest .
docker run -d --name alphaflow-api -p 8000:8000 alphaflow:latest
```

```bash
# Full MLOps stack (FastAPI + Prefect Server + PostgreSQL)
docker compose up --build -d
# FastAPI Dashboard: http://127.0.0.1:8000/
# Prefect Server UI: http://127.0.0.1:4200/
```

---

## Running Linting & Automated Tests

All 20 tests run offline against `data/sample/` (covering data ingestion/validation, all 7 ML tasks, FastAPI endpoints, Prefect orchestration, and Evidently data integrity/drift/threshold gates):

```bash
ruff check src tests flows
```

```bash
# macOS / Linux
ALPHAFLOW_DATA_MODE=sample pytest -v
```

```powershell
# Windows PowerShell
$env:ALPHAFLOW_DATA_MODE = "sample"
pytest -v
```

---

## Project Architecture & Team Contributions

AlphaFlow unifies all seven ML task families (**Time Series Forecasting**, **Classification**, **Regression**, **Clustering**, **PCA Dimensionality Reduction**, **FP-Growth Association Rules**, and **Hybrid Content-Based Recommendation**) with walk-forward backtesting, FastAPI serving, Evidently automated ML testing, Prefect orchestration, Docker containerization, and GitHub Actions CI/CD.

| Member | Role | Core Responsibility |
|---|---|---|
| **Member 1** | Data & Feature Engineer | Raw data ingestion, data quality validation, EDA, and financial feature engineering |
| **Member 2** | Predictive ML Engineer | Supervised forecasting models (Regression, Classification, Time Series) and model registry |
| **Member 3** | Analytics & Backtesting Engineer | Unsupervised/pattern models (Clustering, PCA, Association, Recommendation), experiment tracking, and trading simulation |
| **Member 4** | MLOps & Full-Stack Engineer | REST API, web dashboard, pipeline orchestration, Docker, and CI/CD automation |

---

## Documentation

- **Instructor Evaluation & Windows/Mac Run Guide:** [docs/INSTRUCTOR_GUIDE.md](docs/INSTRUCTOR_GUIDE.md)
- **Project Report (LaTeX Source):** [docs/PROJECT_REPORT.tex](docs/PROJECT_REPORT.tex)
- **Project Report (Markdown):** [docs/PROJECT_REPORT.md](docs/PROJECT_REPORT.md)
- **Data Quality & Live PSX Probe Report:** [docs/DATA_QUALITY_REPORT.md](docs/DATA_QUALITY_REPORT.md)
- **ML Experiments & Backtest Results:** [docs/experiments.md](docs/experiments.md)
- **ML & MLOps Observations:** [docs/OBSERVATIONS.md](docs/OBSERVATIONS.md)
