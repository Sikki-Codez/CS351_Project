# AlphaFlow

**End-to-End Machine Learning Deployment & MLOps Pipeline for the Pakistan Stock Exchange (KSE-100)**

> **Course:** CS351 Artificial Intelligence — Ghulam Ishaq Khan Institute of Engineering Sciences and Technology (GIKI)  
> **Domain:** Economics & Finance  
> **Instructor:** Dr. Ali Imran Sandhu

> **Disclaimer:** AlphaFlow is an academic decision-support and MLOps engineering project. **It is NOT financial advice**, makes no guarantee of profit, and uses delayed end-of-day public market data. Equity markets exhibit near-random-walk behavior; historical or backtested performance does not guarantee future results.

## Overview

AlphaFlow ingests historical KSE-100 index records (2008–2023) and merges them with live end-of-day Pakistan Stock Exchange (PSX) market data for KSE-100 constituents. All seven required ML task families are unified in a single stock-market workflow:

1. **Time Series Forecasting** — KSE-100 index & per-stock return forecasting
2. **Classification** — Next-5-trading-day direction (up/down)
3. **Regression** — Next-5-trading-day return & volatility estimation
4. **Clustering** — Per-stock risk/return profiles & market volatility regimes
5. **Dimensionality Reduction** — PCA factor decomposition of the stock-return matrix
6. **Association Rules** — Apriori vs FP-Growth on daily market/sector events
7. **Recommendation** — Content-based stock similarity & risk-profile recommender

Plus walk-forward cross-sectional backtesting, FastAPI serving, automated ML testing, Prefect orchestration, Docker containerization, and GitHub Actions CI/CD.

## Repository Structure

```text
AlphaFlow/
├── data/
│   ├── raw/            # Historical KSE-100 CSV
│   ├── processed/      # Merged & validated datasets (gitignored)
│   ├── cache/          # Polite API disk cache (gitignored)
│   └── sample/         # Frozen 10-stock + index subset for CI/tests
├── src/
│   ├── ingestion/      # DataSource interface, PSX clients, cleaning, validation
│   ├── features/       # Strictly causal feature engineering (Stage 2)
│   ├── models/         # ML tasks & model registry (Stage 2)
│   ├── evaluation/     # Metrics & experiment logging (Stage 2)
│   ├── backtest/       # Walk-forward cross-sectional backtester (Stage 2)
│   └── api/            # FastAPI serving layer (Stage 3)
├── flows/              # Prefect orchestration flows (Stage 4)
├── tests/              # Unit, data-validation, API & ML tests
├── notebooks/          # Exploratory data analysis
├── models/             # Versioned model artifacts (gitignored)
├── experiments/        # Experiment log CSV
├── docs/               # Project statement, reports, diagrams, plain-language guide
└── .github/workflows/  # GitHub Actions CI/CD (Stage 5)
```

## Quick Start

```bash
# 1. Create and activate Python 3.11+ virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install pinned dependencies
pip install -r requirements.txt

# 3. Train all 7 ML tasks + backtest (offline sample mode, ~15s)
python -m src.models.train_all --mode sample

# 4. Launch FastAPI + Interactive Live-Demo Dashboard
uvicorn src.api.main:app --host 127.0.0.1 --port 8000
# Dashboard: http://127.0.0.1:8000/  |  Swagger UI: http://127.0.0.1:8000/docs

# 5. Run Prefect orchestrated pipeline (offline sample mode)
python -m flows.alphaflow_pipeline --mode sample

# 6. Run automated tests (unit + API + Prefect + Evidently ML checks) & linter
ruff check src tests flows
pytest -v
```

### Key Documentation
- **Complete Project Report (Deliverable 2 + Mermaid Diagrams):** [docs/PROJECT_REPORT.md](docs/PROJECT_REPORT.md)
- **ML Observations & Analysis (Objective 6):** [docs/OBSERVATIONS.md](docs/OBSERVATIONS.md)
- **Experiments & Backtest Results:** [docs/experiments.md](docs/experiments.md)
- **Clean-Clone Runbook:** [docs/RUN.md](docs/RUN.md)
- **Plain-Language Overview:** [docs/PROJECT_DESCRIPTION.md](docs/PROJECT_DESCRIPTION.md)
