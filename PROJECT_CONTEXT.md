# AlphaFlow — Project Context (Quick Traversal Reference)

> **Purpose:** Compact map of the repository, architecture, modules, models, endpoints, and completed stage status for fast traversal.

---

## 1. Identity & Constraints
- **Course:** CS351 Artificial Intelligence (GIKI) — End-to-End ML Deployment & MLOps Pipeline
- **Domain:** Economics & Finance — Pakistan Stock Exchange (PSX / KSE-100)
- **Python / Tooling:** Python `>=3.11` (`pandas==2.3.3` pinned `<3.0` for `evidently==0.7.23`; `fastapi==0.115.14` + `prefect==3.3.7` conflict-free; 100% CPU-only, zero XGBoost/NVIDIA bloat); `ruff` (`line-length=100`); `pytest` (`testpaths=["tests"]`).
- **Config:** `src/config.py` (`Settings`, `get_settings()`) loads `.env`.

---

## 2. Active ML Models (All 7 CS351 Tasks — Pure CPU)
1. **Time Series (`src/models/timeseries.py`):** `NaivePersistence` baseline vs **ANN (`MLPRegressor` + `StandardScaler`)**
2. **Classification (`src/models/classification.py`):** `DecisionTreeClassifier` baseline vs **Random Forest (`RandomForestClassifier`)**
3. **Regression (`src/models/regression.py`):** `NaiveMeanBaseline` & `DecisionTreeRegressor` vs **Random Forest (`RandomForestRegressor`)** (5d return & 5d volatility)
4. **Clustering (`src/models/clustering.py`):** **K-Means** (stock risk/return segments + 3 KSE-100 volatility regimes)
5. **Dimensionality Reduction (`src/models/pca_reduction.py`):** **PCA** (`n=2` vs `n=10`)
6. **Association Rules (`src/models/association.py`):** **FP-Growth** (`mlxtend`)
7. **Recommendation (`src/models/recommendation.py`):** **Hybrid Cosine Similarity** (return correlation + risk/return features, leak-free)

---

## 3. Repository & Module Map

| Area | Path | Key Contents / Entrypoints |
|---|---|---|
| **Root** | `CS351_Project/` | `README.md`, `run_demo.sh`, `Dockerfile`, `.dockerignore`, `docker-compose.yml`, `pyproject.toml`, `requirements.txt`, `.env.example`, `.gitignore` |
| **Docs** | `docs/` | `INSTRUCTOR_GUIDE.md`, `PROJECT_REPORT.md` (5 Mermaid diagrams), `OBSERVATIONS.md`, `experiments.md`, `DATA_QUALITY_REPORT.md`, `PROJECT_DESCRIPTION.md`, `REQUIREMENTS_CHECKLIST.md`, `RUN.md`, `figures/*.png` |
| **Data** | `data/` | `raw/KSE100 200802023.csv`, `sample/` (10 stocks + index, committed for offline CI), `processed/` & `cache/` (gitignored) |
| **Ingestion** | `src/ingestion/` | `psx_reader.py` (`PSXDataReader` adapted from `psx-data-reader` for live `dps.psx.com.pk`), `datasource.py` (`PSXDataReaderSource` primary + `PSXDataSource` & cache fallbacks), `historical_csv.py`, `validation.py`, `pipeline.py`, `make_samples.py` |
| **Features** | `src/features/engineering.py` | 26 causal stock features, 14 index features, 5-trading-day chronological embargo split |
| **Models & Backtest** | `src/models/`, `src/backtest/engine.py` | All 7 ML task modules, `registry.py` (`models/<task>/latest.json`), `train_all.py`, walk-forward backtester |
| **FastAPI & UI** | `src/api/` | `main.py` (13+ endpoints + `/` investor dashboard), `model_store.py`, `schemas.py`, `logging_config.py`, `static/` (`index.html`, `styles.css`, `app.js` — zero-CDN offline investor UI with investment advisor) |
| **Prefect Flows** | `flows/` | `alphaflow_pipeline.py` (6 tasks with retries & Evidently gating + `--serve` Mon–Fri schedule), `notifications.py` (Discord webhook) |
| **CI/CD** | `.github/workflows/` | `ci.yml` (Ruff + Pytest + Evidently), `train.yml` (manual/scheduled training), `cd.yml` (gated Docker build + smoke test + GHCR push) |
| **Tests (19 Offline)** | `tests/` | `test_ingestion.py`, `test_models.py`, `test_api.py`, `test_flows.py`, `test_ml_checks.py` (Evidently) |
| **Private Prep** | `study_prep/` *(gitignored)* | `01_DEEP_DIVE_EXPLAINER.md`, `02_PRESENTATION_PITCH_SCRIPT.md`, `03_INSTRUCTOR_QA_CHEATSHEET.md` |

---

## 4. Stage Progress
- **All Stages 1–6 Complete & Verified:** `ruff check src tests flows` (0 errors), `pytest -v` (19/19 passed offline), auto-opening `./run_demo.sh` launcher ready.
