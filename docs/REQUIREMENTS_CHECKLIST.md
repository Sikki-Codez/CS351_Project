# CS351 Project Requirements Checklist

**Course:** CS351 Artificial Intelligence — Faculty of Computer Science and Engineering, GIKI  
**Instructor:** Dr. Ali Imran Sandhu  
**Submission Deadline:** Friday, 18 December 2026  
**Project Title:** AlphaFlow — Financial Intelligence Platform (End-to-End ML Deployment & MLOps Pipeline)  
**Selected Domain:** Economics & Finance  
**Source of Truth:** [`CS351_Project_Statement_ML_Engineering (1).pdf`](./CS351_Project_Statement_ML_Engineering%20(1).pdf)

---

## Phase 0 — Repository Setup & Requirement Audit
- [x] Read official project statement PDF and extract all objectives & deliverables
- [x] Move project statement PDF from `data/` to `docs/`
- [x] Create `docs/REQUIREMENTS_CHECKLIST.md`
- [x] Initialize Git repository, configure `origin` (`https://github.com/Sikki-Codez/CS351_Project.git`), and integrate remote commits safely
- [x] Create `.gitignore` (Python, venv, `.env`, `models/`, large raw datasets, notebook checkpoints, IDE/OS files)
- [x] Inspect `data/raw/` and `data/sample/` and document actual schemas & data quality findings
- [x] Commit Phase 0 and push to `origin/main`

---

## Phase 1 — Foundation, Ingestion & EDA
- [x] Create repository skeleton (`src/`, `flows/`, `tests/`, `notebooks/`, `models/`, `docs/`, `experiments/`, `.github/workflows/`)
- [x] Create Python 3.11 `.venv` and pin all dependencies in `requirements.txt` (including `tensorflow-cpu`, `xgboost`, `deepchecks`, `prefect`, `fastapi`)
- [x] Implement relative-path & env-var config (`src/config.py`) and `.env.example`
- [x] Implement ingestion, cleaning, and quality reports for all 3 datasets (`src/ingestion/`)
- [x] Audit `Complain`, `Satisfaction Score`, `Card Type`, and `Point Earned` for target leakage
- [x] Build reproducible sample generator (`src/ingestion/make_samples.py`) and commit `data/sample/` + `data/README.md`
- [x] Create and execute EDA notebooks (`notebooks/01_eda_bank_churn.ipynb`, `02_eda_online_retail.ipynb`, `03_eda_kse100.ipynb`)
- [x] Commit Phase 1 and push to `origin/main`

---

## Phase 2 — ML Tasks, Experiment Tracking & Figures
- [x] Build feature engineering pipelines (`src/features/`) for Bank, Retail, and KSE-100
- [x] Implement versioned artifact registry (`src/models/registry.py`) with `metrics.json`, `metadata.json`, and `latest.json`
- [x] Implement experiment logger (`src/evaluation/experiment_logger.py`) writing `experiments/results.csv` and `docs/experiments.md`
- [x] Implement & train all 7 ML tasks (`train()` + `predict()`), including Keras ANN (`tensorflow-cpu`) and `Complain` leakage ablation
- [x] Generate diagnostic plots in `docs/figures/` and baseline-vs-improved comparison in `docs/experiments.md`
- [x] Commit Phase 2 and push to `origin/main`

---

## Phase 3 — AlphaFlow FastAPI Serving Layer
- [x] Implement startup `ModelStore` (`src/api/model_store.py`) loading `models/<task>/latest.json` once at startup with graceful HTTP 503 on missing models
- [x] Implement Pydantic v2 schemas (`src/api/schemas.py`) with validation and `model_version` in responses
- [x] Implement structured JSON logging & latency middleware (`src/api/logging_config.py`)
- [x] Implement all 9 endpoints in `src/api/main.py` (`/health`, `/predict/churn`, `/predict/churn/batch`, `/predict/balance`, `/segment`, `/recommend/{customer_id}`, `/similar-items/{stock_code}`, `/rules`, `/forecast/kse100`)
- [x] Add `Makefile` (`train-sample`, `train-raw`, `api`, `lint`, `test`)
- [x] Verify all 9 endpoints + 400/404/503 error paths via `TestClient`
- [x] Commit Phase 3 and push to `origin/main`

---

## Domain & Multi-Task ML Scope (PDF Page 1)
- [ ] Clearly state selected domain (**Economics & Finance**) in README and project report introduction
- [x] Include all 7 required ML tasks within one cohesive Financial Intelligence Platform workflow:
  - [x] **Classification:** Bank customer churn (`Exited`) — baseline (Logistic Regression) vs improved (RandomForest / XGBoost), handling class imbalance; metrics: Accuracy, Precision, Recall, F1, ROC-AUC
  - [x] **Regression:** Bank customer `Balance` prediction — baseline (Linear Regression) vs improved (Gradient Boosting); metrics: RMSE, MAE, R²
  - [x] **Clustering:** KMeans on bank customers (elbow + silhouette for $k$) + RFM segmentation on Online Retail data
  - [x] **Dimensionality Reduction:** PCA on bank numeric features (explained variance plot, 2D visualization, optional preprocessing)
  - [x] **Association Rules:** Apriori / FP-Growth (`mlxtend`) on retail invoice baskets with support, confidence, and lift
  - [x] **Recommendation System:** Item-based collaborative filtering (cosine similarity) on customer × product matrix; top-N recommendations & similar items; evaluated via holdout precision@k / hit rate
  - [x] **Time Series Analysis:** KSE-100 daily market forecasting (chronological split, no shuffling) — baseline (Naive + ARIMA) vs improved (XGBoost with lag/rolling features or LSTM); metrics: RMSE, MAE, MAPE

---

## Objective 1 — Build and Deploy ML Models with FastAPI (PDF Page 2)
- [x] Train and version all ML task models (`train()` / `predict()`, saved under `models/<task>/<version>/` with `metrics.json` and `latest` pointer)
- [x] Serve real-time predictions via FastAPI (`src/api/`)
- [x] Handle multiple input types:
  - [x] Health check: `GET /health`
  - [x] JSON structured payload: `POST /predict/churn`, `POST /segment`
  - [x] File upload (CSV batch): `POST /predict/churn/batch`
  - [x] Numeric features payload: `POST /predict/balance`
  - [x] Path & query parameters: `GET /recommend/{customer_id}`, `GET /similar-items/{stock_code}`, `GET /rules`, `GET /forecast/kse100?horizon=N`
- [x] Load models efficiently once at application startup
- [x] Pydantic request/response schemas with model version included in responses
- [x] Structured logging, proper error handling, and clean maintainable code structure

---

## Objective 2 — Implement CI/CD Pipeline Using GitHub Actions (PDF Page 2)
- [ ] `.github/workflows/ci.yml` (on push / PR):
  - [ ] Code checks / linting (`ruff`)
  - [ ] Unit tests (`pytest` on `data/sample/`)
  - [ ] Data validation checks
  - [ ] Automated ML tests (DeepChecks / equivalent)
  - [ ] Fail fast (non-zero exit) before deployment if any check fails
- [ ] `.github/workflows/train.yml`:
  - [ ] Manual trigger (`workflow_dispatch`) and trigger on `data/` changes
  - [ ] Runs training pipeline on sample data
- [ ] `.github/workflows/cd.yml` (on `main` after CI passes):
  - [ ] Build Docker image and push to GitHub Container Registry (GHCR)
  - [ ] Deployment step (free tier or clearly documented deployment hook)
- [ ] Document required GitHub secrets in `README.md`

---

## Objective 3 — Orchestrate ML Workflows Using Prefect (PDF Page 2)
- [ ] Build `flows/training_flow.py` orchestrating:
  - [ ] Data ingestion
  - [ ] Data validation
  - [ ] Feature engineering
  - [ ] Model training
  - [ ] Evaluation
  - [ ] Saving and versioning models
- [ ] Implement error handling and task retry logic with retry delay
- [ ] Implement success/failure notifications via Discord webhook (`DISCORD_WEBHOOK_URL`, skipping gracefully if unset)
- [ ] Document commands to run locally and to schedule/deploy the Prefect flow

---

## Objective 4 — Implement Automated Testing for ML Models (PDF Page 2)
- [ ] Unit tests for ingestion, feature engineering, and FastAPI endpoints (`TestClient`)
- [ ] Automated ML testing suite (DeepChecks or equivalent):
  - [ ] Data integrity checks
  - [ ] Train-vs-new-data drift detection
  - [ ] Model performance metric threshold validation
- [ ] Run on `data/sample/` only for fast CI execution and exit non-zero on failure

---

## Objective 5 — Containerize the Entire System (PDF Pages 2–3)
- [ ] Multi-stage slim `Dockerfile` for the FastAPI service (non-root user, `HEALTHCHECK`)
- [ ] `.dockerignore` to keep image lean and exclude raw data/secrets/caches
- [ ] Build and verify Docker image responds on `GET /health`
- [ ] **(Optional Bonus)** `docker-compose.yml` orchestrating FastAPI API + Prefect server + PostgreSQL database

---

## Objective 6 — ML Experimentation & Observations (PDF Page 3)
- [x] Run multiple ML experiments across all 7 tasks
- [x] Log results (`experiments/results.csv` or MLflow) with task-appropriate metrics
- [x] Compare baseline vs improved models in `docs/experiments.md`
- [x] Save visualization plots to `docs/figures/`
- [ ] Provide documented observations on:
  - [ ] Best-performing model
  - [ ] Data quality issues
  - [ ] Overfitting / underfitting patterns
  - [ ] Deployment speed improvements with CI/CD
  - [ ] Reliability improvements via Prefect orchestration

---

## Expected Deliverables (PDF Page 3)
### 1. Source Code Repository (GitHub)
- [x] FastAPI application (`src/api/`)
- [ ] Prefect workflow (`flows/training_flow.py`)
- [ ] `Dockerfile` and `docker-compose.yml`
- [x] ML model training scripts (`src/models/`)
- [ ] Automated unit & ML tests (`tests/`)
- [ ] GitHub Actions workflow files (`.github/workflows/`)
- [x] Reproducible sample generation script (`src/ingestion/make_samples.py`) & `data/README.md`
- [x] EDA notebooks (`notebooks/`)
- [x] Pinned `requirements.txt` (Python 3.11), `.env.example`, and collaboration-friendly `README.md`

### 2. Project Report & Technical Documentation (`docs/`)
- [ ] Introduction and problem statement (explicitly stating Economics & Finance domain)
- [ ] ML experiments & baseline-vs-improved comparison (`docs/experiments.md`)
- [ ] System architecture diagram (Mermaid)
- [ ] Containerization workflow diagram (Mermaid)
- [ ] CI/CD pipeline explanation & diagram (Mermaid)
- [ ] Prefect orchestration flow diagram (Mermaid)
- [ ] Complete methodology flow diagram (Mermaid)
- [ ] Clean-clone runbook (`docs/RUN.md`)
- [ ] Final observations, limitations, and future work (`docs/OBSERVATIONS.md`)
