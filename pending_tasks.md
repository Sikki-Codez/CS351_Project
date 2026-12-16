# AlphaFlow — Pending Tasks & Completion Status

**Project:** AlphaFlow (CS351 AI Semester Project — End-to-End ML Deployment & MLOps Pipeline)  
**Domain:** Economics & Finance (Pakistan Stock Exchange / KSE-100)  
**Deadline:** Friday, 18 December 2026

## All Core Stages Implemented
- [x] **Stage 1 (Data Layer):** Historical CSV loader, live PSX `DataSource` + fallback, OHLCV validation/repair, frozen `data/sample/`, EDA notebook, `docs/DATA_QUALITY_REPORT.md`.
- [x] **Stage 2 (ML & Backtest):** Strictly causal features, 5-day embargo split, all 7 ML task families, versioned registry, walk-forward backtest, `experiments/results.csv`, `docs/experiments.md`.
- [x] **Stage 3 (FastAPI + Automated ML Testing + Live-Demo UI):** 13+ FastAPI endpoints, zero-CDN offline interactive dashboard (`src/api/static/`), Evidently data integrity/drift/threshold tests (`tests/test_ml_checks.py`).
- [x] **Stage 4 (Prefect Orchestration):** `flows/alphaflow_pipeline.py` (6 tasks with retries & Evidently gating), `flows/notifications.py` (Discord webhook), `tests/test_flows.py`.
- [x] **Stage 5 (Docker & GitHub Actions CI/CD):** Multi-stage slim `Dockerfile`, `.dockerignore`, bonus `docker-compose.yml` (API + Prefect + Postgres), `.github/workflows/ci.yml`, `train.yml`, `cd.yml`.
- [x] **Stage 6 (Observations & Final Report):** `docs/OBSERVATIONS.md`, `docs/PROJECT_REPORT.md` (with all 5 Mermaid diagrams), updated `docs/RUN.md`, `README.md`, and one-command demo launcher `run_demo.sh`.

## Verification & Submission Status
- [x] Verified `ruff check src tests flows` (0 issues) and `pytest -v` (20/20 passed offline: `psx-data-reader` & ingestion, 7 ML tasks, FastAPI endpoints + beginner dashboard, Prefect 6-task flow, Evidently integrity/drift/threshold gates).
- [ ] Optional: Set `DISCORD_WEBHOOK_URL` in `.env` / GitHub Secrets to demo live Discord alerts.
