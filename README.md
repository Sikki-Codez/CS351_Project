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

## Quick Start (Stage 1)

```powershell
# 1. Create and activate Python 3.11 virtual environment
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install pinned dependencies
pip install -r requirements.txt

# 3. Run unit tests (offline, uses data/sample only)
pytest -q

# 4. Run linter
ruff check src tests
```

For a non-technical overview of how AlphaFlow works, see [docs/PROJECT_DESCRIPTION.md](docs/PROJECT_DESCRIPTION.md).
