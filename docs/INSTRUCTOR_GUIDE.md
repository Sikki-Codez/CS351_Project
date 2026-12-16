# AlphaFlow — Instructor Evaluation & Quick-Run Guide

**Course:** CS351 Artificial Intelligence — GIKI  
**Instructor:** Dr. Ali Imran Sandhu  
**Domain:** Economics & Finance (Pakistan Stock Exchange — KSE-100)  
**Student:** Misbah Ullah

---

## 1. Fastest Way to Run & Inspect the Complete System (1 Command)

Everything runs **100% offline** using the frozen `data/sample/` dataset (no API keys, no GPU required):

```bash
git clone https://github.com/Sikki-Codez/CS351_Project.git
cd CS351_Project
./run_demo.sh
```

What `./run_demo.sh` automatically executes in sequence:
1. Creates `.venv` and installs pinned CPU-only dependencies (`requirements.txt`).
2. Runs **Ruff** code quality checks (`ruff check src tests flows`).
3. Runs all **20 offline Pytest tests** — ingestion/validation (including `PSXDataReader`), all 7 ML tasks, FastAPI endpoints, Prefect orchestration flow, and **Evidently** automated ML quality gates (`tests/test_ml_checks.py`).
4. Runs the **Prefect orchestrated pipeline** (`flows/alphaflow_pipeline.py`) to train, gate, and promote all 8 versioned artifacts under `models/<task>/latest.json`.
5. Starts **FastAPI** on `http://127.0.0.1:8000` and automatically opens the **Investor-Friendly Dashboard** in the browser.

*(For an instant restart after the first run, use `./run_demo.sh --skip-tests`. For Docker, use `./run_demo.sh --docker` or `docker compose up --build -d`.)*

---

## 2. Live Web Views to Inspect

- **Beginner-Friendly Stock Dashboard:** `http://127.0.0.1:8000/` *(zero jargon, zero hardcoded fake values, live PSX prices)*
  - **"Where Should I Invest?"** — Choose comfort level (*Play It Safe*, *Balanced*, *Go for Growth*), optionally enter any PKR budget to calculate real share counts, and exclude companies you already own.
  - **Today's Top Stocks** — Active KSE-100 companies with real latest PSX share prices, next-week outlook, price stability, and an honest past reality check.
  - **Explore a Company** — Next-week outlook, company style, price stability, interactive SVG trend chart (5/10/15 days), and similar companies to compare.
  - **Overall Market (KSE-100)** — KSE-100 10-day market trend + plain-English industry co-movement patterns.
  - **Check a Stock List & What-If** — Batch CSV upload (with 1-click *Download Example CSV*) + plain-English *What-If Scenario Tester*.
- **Interactive Swagger / OpenAPI Docs:** `http://127.0.0.1:8000/docs`
- **Health Endpoint:** `http://127.0.0.1:8000/health`

---

## 3. Rubric Mapping — Where to Verify Each CS351 Objective

| CS351 Requirement | Where to Verify in Repository | Verification Command |
|---|---|---|
| **Domain + All 7 ML Tasks** | `src/models/` (`timeseries.py`, `classification.py`, `regression.py`, `clustering.py`, `pca_reduction.py`, `association.py`, `recommendation.py`) | `python -m src.models.train_all --mode sample` |
| **Obj 1: FastAPI Serving** *(JSON, numeric features, CSV upload)* | `src/api/main.py`, `model_store.py`, `schemas.py`, `logging_config.py`, `src/api/static/` | `pytest -v tests/test_api.py` |
| **Obj 2: GitHub Actions CI/CD** | `.github/workflows/ci.yml`, `train.yml`, `cd.yml` | Inspect GitHub Actions tab |
| **Obj 3: Prefect Orchestration** *(retries + Discord alerts)* | `flows/alphaflow_pipeline.py`, `flows/notifications.py` | `pytest -v tests/test_flows.py` |
| **Obj 4: Automated ML Testing** *(Evidently: integrity, drift, thresholds)* | `tests/test_ml_checks.py` | `pytest -v tests/test_ml_checks.py` |
| **Obj 5: Docker + Bonus Compose** | `Dockerfile` (multi-stage slim, non-root, `/health`), `.dockerignore`, `docker-compose.yml` (API + Prefect + Postgres) | `docker compose up --build -d` |
| **Obj 6: Experiments & Observations** | `experiments/results.csv`, `docs/experiments.md`, `docs/OBSERVATIONS.md` | Open Markdown / CSV |
| **Deliverable 2: Project Report** *(with 5 Mermaid diagrams)* | `docs/PROJECT_REPORT.md` | Open in GitHub / Markdown viewer |
