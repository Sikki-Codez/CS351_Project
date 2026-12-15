# AlphaFlow — Project Context (Quick Traversal Reference)

> **Purpose:** Compact map of the repository, architecture, modules, endpoints, and stage status so future sessions can navigate immediately without re-scanning all files.

---

## 1. Identity & Constraints
- **Course:** CS351 Artificial Intelligence (GIKI) — End-to-End ML Deployment & MLOps Pipeline
- **Domain:** Economics & Finance — Pakistan Stock Exchange (PSX / KSE-100)
- **Python / Tooling:** Python `>=3.11` (`pandas==2.3.3` pinned `<3.0` for `evidently==0.7.23`); `ruff` (`line-length=100`, `select=["E","F","I","W","UP","B"]`, `ignore=["B008"]`); `pytest` (`testpaths=["tests"]`, `pythonpath=["."]`).
- **Config:** `src/config.py` (`Settings`, `get_settings()`) loads `.env` (`ALPHAFLOW_DATA_MODE`, `ALPHAFLOW_DATA_DIR`, `ALPHAFLOW_MODELS_DIR`, `PSX_*`, `ALPHAFLOW_TRANSACTION_COST_BPS=25.0`, `DISCORD_WEBHOOK_URL`, `PREFECT_API_URL`, `LOG_LEVEL`).

---

## 2. Repository & Module Map

| Area | Path | Key Contents / Entrypoints |
|---|---|---|
| **Root** | `CS351_Project/` | `README.md`, `pyproject.toml`, `requirements.txt`, `.env.example`, `.gitignore`, `pending_tasks.md` |
| **Docs** | `docs/` | `CS351_Project_Statement_ML_Engineering.pdf`, `REQUIREMENTS_CHECKLIST.md`, `PROJECT_DESCRIPTION.md`, `DATA_QUALITY_REPORT.md`, `experiments.md`, `RUN.md`, `figures/*.png` |
| **Data** | `data/` | `raw/KSE100 200802023.csv`, `sample/` (`kse100_index_sample.csv`, `kse100_stocks_sample.csv`, `constituents_sample.csv`, `sample_metadata.json`), `processed/` (gitignored), `cache/` (gitignored) |
| **Ingestion** | `src/ingestion/` | `datasource.py` (`DataSource`, `PSXDataSource`, `PyPSXFallbackDataSource`, `CachedOnlyDataSource`, `FallbackChainDataSource`), `historical_csv.py` (`load_historical_kse100_csv`), `validation.py` (`validate_ohlcv`, `assert_ohlcv_valid`, `filter_liquid_universe`), `pipeline.py` (`run_ingestion`, `merge_index_history`), `make_samples.py` |
| **Features** | `src/features/engineering.py` | `STOCK_FEATURE_COLUMNS` (26 causal features), `INDEX_FEATURE_COLUMNS` (14), `load_datasets()`, `build_index_features()`, `build_stock_features()`, `chronological_embargo_split(..., embargo_days=5)` |
| **Models (7 Tasks)** | `src/models/` | `timeseries.py`, `classification.py`, `regression.py`, `clustering.py`, `pca_reduction.py`, `association.py`, `recommendation.py` |
| **Registry & Runner** | `src/models/` | `registry.py` (`save_model_artifact`, `load_latest_model` -> `models/<task>/<UTC_version>/` + `latest.json`), `train_all.py` (`train_all(mode="full"|"sample")`) |
| **Backtest & Eval** | `src/backtest/engine.py`, `src/evaluation/experiment_logger.py` | `run_backtest()` (walk-forward weekly Top-N vs KSE-100 & random MC), `log_experiment()`, `generate_experiments_markdown()` -> `experiments/results.csv`, `docs/experiments.md` |
| **FastAPI** | `src/api/` | `main.py` (`create_app`, `app`), `model_store.py` (`ModelStore`, `ALL_TASKS`), `schemas.py` (`DISCLAIMER`, `MODEL_SKILL_NOTE`, Pydantic models), `logging_config.py` (`JsonFormatter`) |
| **Tests (Offline)** | `tests/` | `test_ingestion.py`, `test_models.py`, `test_api.py` (12 endpoints), `test_ml_checks.py` (Evidently `DataSummaryPreset`, `DataDriftPreset`, metric thresholds) |
| **Pending Dirs/Files** | — | `flows/` (missing), `Dockerfile` / `.dockerignore` / `docker-compose.yml` (missing), `.github/workflows/*.yml` (only `.gitkeep`), `docs/OBSERVATIONS.md` (missing), Final Report (missing) |

---

## 3. End-to-End Data & Execution Flow
1. **Ingest:** `python -m src.ingestion.pipeline --workers 4` (or `--offline`) -> `data/processed/` (`kse100_index.parquet`, `kse100_stocks.parquet`, `constituents.csv`, `ingestion_metadata.json`).
2. **Sample:** `python -m src.ingestion.make_samples` -> `data/sample/` (10 bellwether stocks + KSE-100 index, ~3 years, committed to Git for offline CI).
3. **Train:** `python -m src.models.train_all --mode sample` (or `--mode full`) -> trains all 7 tasks + backtest -> saves `models/<task>/latest.json` (8 tasks in `ALL_TASKS`: `timeseries`, `classification`, `regression`, `clustering`, `pca`, `association`, `recommendation`, `backtest`) + `experiments/results.csv` + `docs/experiments.md`.
4. **Serve:** `uvicorn src.api.main:app --host 127.0.0.1 --port 8000` -> `ModelStore` auto-detects `full` vs `sample` mode, loads `models/<task>/latest.json`, returns HTTP `503` if missing.
5. **Verify:** `ruff check src tests` and `pytest -v` (all offline on `data/sample/`).

---

## 4. FastAPI Endpoints (`src/api/main.py`)
- `GET /health` — status (`ok` / `degraded`), `data_mode`, `loaded_models`, `missing_models`
- `GET /data/status` — dataset row counts, symbols, date ranges
- `POST /predict/direction` — JSON (`symbol` or explicit `StockFeaturePayload`)
- `POST /predict/return` — numeric `StockFeaturePayload`
- `POST /predict/direction/batch` — CSV file upload (`symbol` or feature columns)
- `GET /forecast/{symbol}?horizon=5` — index (`KSE100`) or stock forecast
- `GET /segments/{symbol}` — clustering risk/return segment
- `GET /similar-stocks/{symbol}?top_n=5` — content-based peer similarity
- `POST /recommend` — risk-profile portfolio recommendations (`conservative|moderate|aggressive`)
- `GET /rules?limit=20&lead_lag_only=false` — market/sector association rules
- `GET /signals/top?n=10` — top ranked latest signals (includes `model_skill_note`)
- `GET /backtest/summary` — walk-forward backtest & benchmark diagnostics

---

## 5. Stage Progress
- **Done:** Stage 1 (Ingestion/Validation/EDA), Stage 2 (7 ML Tasks + Backtest + Experiments), Stage 3 (FastAPI + Offline API & Evidently ML Tests).
- **Pending:** Stage 4 (Prefect + Discord webhook), Stage 5 (Dockerfile + optional Compose + GitHub Actions CI/train/CD), Stage 6 (`docs/OBSERVATIONS.md` + Final Report with Mermaid diagrams + `docs/RUN.md` updates). See `pending_tasks.md` for details.
