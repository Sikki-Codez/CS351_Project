# CS351 Project Requirements Checklist — AlphaFlow

Source of truth: [CS351_Project_Statement_ML_Engineering.pdf](CS351_Project_Statement_ML_Engineering.pdf)  
Selected Domain: **Economics & Finance** (Pakistan Stock Exchange / KSE-100)  
Submission Deadline: **Friday, 18 December 2026**

---

## Domain & Multi-Task ML Coverage
- [x] Select ONE domain (**Economics & Finance**) and document clearly
- [x] Classification (next-5-trading-day stock direction, baseline vs improved)
- [x] Regression (next-5-day return & volatility, baseline vs improved)
- [x] Dimensionality Reduction (PCA on stock-return matrix)
- [x] Recommendation System (content-based stock similarity & risk-profile recommender)
- [x] Time Series Analysis (KSE-100 index & per-stock return forecasting, naive/ARIMA vs XGBoost)
- [x] Clustering (per-stock risk/return clusters & market volatility regimes)
- [x] Association Rules (Apriori vs FP-Growth on daily market events)

## Objective 1: Build and Deploy ML Models with FastAPI
- [x] Train ML models across all required tasks with versioned artifacts
- [x] Serve real-time predictions via FastAPI
- [x] Endpoints for JSON, numeric features, and CSV file upload
- [x] Efficient model loading (`latest.json`, 503 if missing), structured logging, maintainable code

## Objective 2: Implement CI/CD Pipeline Using GitHub Actions
- [ ] Automated code checks (`ruff`)
- [ ] Automated unit tests and ML tests (`pytest`, DeepChecks/Evidently)
- [ ] Automated data validation
- [ ] Model training trigger workflow (`train.yml`, sample mode)
- [ ] Container image build & push to GHCR (`cd.yml`)
- [ ] Deployment pipeline gated on passing tests/checks

## Objective 3: Orchestrate ML Workflows Using Prefect
- [ ] Prefect flow: Data ingestion -> validation -> feature engineering -> training -> evaluation -> versioning & promotion
- [ ] Error handling & retry logic with delay
- [ ] Success/failure notifications via Discord webhook (`DISCORD_WEBHOOK_URL`)
- [ ] Schedule documentation (Mon–Fri after PSX close, PKT)

## Objective 4: Implement Automated Testing for ML Models
*(Implemented using **Evidently** as the DeepChecks-equivalent ML testing framework, as permitted by the project statement.)*
- [x] Data integrity checks
- [x] Drift detection (old window vs newer window)
- [x] Performance threshold checks
- [x] CI exits non-zero on failure to block deployment

## Objective 5: Containerize the Entire System
- [ ] Multi-stage slim `Dockerfile` for FastAPI (non-root, healthcheck, `.dockerignore`)
- [ ] Build and verify image & `/health`
- [ ] Optional bonus: `docker-compose.yml` orchestrating API + Prefect + Postgres

## Objective 6: ML Experimentation & Observations
- [x] Run multiple ML experiments and log to `experiments/results.csv` & `docs/experiments.md`
- [x] Compare baseline vs improved models with honest metrics
- [x] Walk-forward cross-sectional backtest vs KSE-100 buy-and-hold
- [ ] Document observations: best model, data quality, over/underfitting, CI/CD speed, Prefect reliability

## Stage 1 Data Layer Milestones
- [x] Archive old repo to `archive/v1-old-pipeline` and reset `main`
- [x] Project directory skeleton, `.gitignore`, `.env.example`, `README.md`
- [x] Live PSX data probe (`psxdata`) + `DataSource` interface with `pypsx-toolkit` fallback
- [x] Historical KSE-100 CSV loader + live PSX constituent downloader + merged validated dataset
- [x] Frozen `data/sample/` subset via `src/ingestion/make_samples.py`
- [x] EDA notebook + `docs/DATA_QUALITY_REPORT.md`
- [x] Unit tests (`pytest`) and linting (`ruff`) passing offline
- [x] Plain-language `docs/PROJECT_DESCRIPTION.md` initialized for Stage 1

## Deliverable 2: Project Report Documentation (Stage 6)
- [ ] Introduction and problem statement
- [ ] ML experiments & comparison
- [ ] System architecture diagram (Mermaid)
- [ ] Containerization workflow diagram (Mermaid)
- [ ] CI/CD pipeline diagram & explanation (Mermaid)
- [ ] Prefect orchestration flow diagram (Mermaid)
- [ ] Complete methodology flow diagram (Mermaid)
- [ ] Final observations, limitations, and future work (`docs/OBSERVATIONS.md`)
- [ ] Clean-clone runbook (`docs/RUN.md`)
