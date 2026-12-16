# AlphaFlow — CS351 Semester Project Report

**Course:** CS351 Artificial Intelligence — Ghulam Ishaq Khan Institute of Engineering Sciences and Technology (GIKI)  
**Instructor:** Dr. Ali Imran Sandhu  
**Selected Domain:** **Economics & Finance** (Pakistan Stock Exchange — KSE-100)  
**Submission Deadline:** Friday, 18 December 2026

> **Academic Disclaimer:** AlphaFlow is an academic ML engineering and MLOps project, **not financial advice**. Equity markets exhibit near-random-walk behavior; historical and backtested results do not guarantee future performance.

---

## 1. Introduction & Problem Statement

### Selected Domain: Economics & Finance
Financial markets—specifically emerging markets like the **Pakistan Stock Exchange (PSX)**—generate noisy, non-stationary time series affected by corporate actions (stock splits, bonus issues), liquidity disparities, and macroeconomic regime shifts. Most academic ML projects stop at static notebooks without addressing data leakage, model versioning, automated drift/integrity testing, workflow orchestration, containerization, or continuous delivery.

### Problem Statement
**AlphaFlow** solves this gap by designing, testing, orchestrating, containerizing, and deploying a production-grade, end-to-end MLOps system for the **KSE-100 index and its 100 constituent equities**. Rather than bloated GPU dependencies or disconnected toy models, AlphaFlow unifies **all seven required machine learning task families** using clean, CPU-efficient algorithms (**Decision Tree**, **Random Forest**, **Artificial Neural Network (`MLPRegressor`)**, **K-Means**, **PCA**, **FP-Growth**, and **Hybrid Cosine Similarity**):

1. **Time Series Forecasting** — Next-day and multi-step KSE-100 index & stock return forecasting (`ANN MLPRegressor` vs Naive baseline)
2. **Classification** — Next-5-trading-day stock direction (`RandomForestClassifier` vs `DecisionTreeClassifier` baseline)
3. **Regression** — Next-5-trading-day stock return & annualized volatility estimation (`RandomForestRegressor` vs `DecisionTreeRegressor`/Naive baseline)
4. **Clustering** — Unsupervised stock risk/return segmentation & market volatility regimes (`K-Means`)
5. **Dimensionality Reduction** — Statistical factor decomposition of the cross-sectional stock-return matrix (`PCA`)
6. **Association Rules** — Mining daily market and sector co-movement / lead-lag events (`FP-Growth`)
7. **Recommendation System** — Content-based hybrid similar-stock finder & risk-profile portfolio recommender (`Cosine Similarity`)

All models are evaluated with a **5-trading-day chronological embargo split** to prevent overlapping-label leakage, validated via a **walk-forward weekly cross-sectional backtest**, served through a **FastAPI web service + live interactive dashboard**, guarded by **Evidently automated ML tests**, orchestrated with **Prefect**, containerized with **Docker & Docker Compose**, and continuously verified via **GitHub Actions CI/CD**.

---

## 2. ML Experiments & Baseline-vs-Improved Comparison

All experiments are logged automatically to `experiments/results.csv` and summarized in [docs/experiments.md](experiments.md) (metrics below from offline reproducible `sample` mode; run `python -m src.models.train_all --mode full` after live PSX ingestion for full 100-stock history).

| Task Family | Baseline Model | Improved / Winner Model | Metric | Baseline Test | Improved Test | Verdict |
|---|---|---|---|---:|---:|---|
| **Time Series (KSE-100)** | `NaivePersistence` | **ANN (`MLPRegressor`)** | Daily Return RMSE | **0.0082** | 0.0092 | Daily index returns are near random walk |
| **Classification (5d Dir)** | `DecisionTreeClassifier` | **Random Forest** (`RandomForestClassifier`) | Test ROC-AUC (Val) | 0.5112 (0.4498) | 0.4749 (**0.5089** val) | Near chance (~0.50); RF wins val selection |
| **Regression (5d Return)** | `NaiveMeanBaseline` / `DecisionTreeRegressor` | **Random Forest** (`RandomForestRegressor`) | Test RMSE | **0.0389** / 0.0415 | 0.0407 | RF beats Decision Tree; Naive mean wins raw returns |
| **Regression (5d Volatility)** | `NaiveMeanBaseline` / `DecisionTreeRegressor` | **Random Forest** (`RandomForestRegressor`) | Test RMSE | 0.1577 / 0.1522 | **0.1474** | RF beats both Naive & Decision Tree on volatility |
| **Clustering (Stocks)** | `KMeans(k=2)` | **K-Means** (optimal `k`) | Silhouette | 0.4354 | **0.4354** | Clean separation of risk/return stock tiers |
| **Clustering (Regimes)** | — | **K-Means (`k=3`)** | Silhouette | — | **0.4231** | Separates Calm, Normal & High-Stress regimes |
| **Dim. Reduction (PCA)** | `PCA(n=2)` | **PCA (`n=10`)** | Explained Variance | 60.95% | **100.00%** *(50.5% full)* | Captures dominant cross-sectional market factors |
| **Association Rules** | — | **FP-Growth** | Runtime (ms) | — | **8.18 ms** | Fast mining of recurring sector/index patterns |
| **Recommendation** | `FeatureCosineOnly` | **Hybrid Cosine Similarity** | Same-Sector Prec@5 | 0.1800 | **0.2000** *(0.208 full)* | Leak-free improvement without using sector labels |
| **Walk-Forward Backtest** | KSE-100 Buy & Hold | Top-N Net (25 bps) | Total Return (Sharpe) | **-1.49%** (**-0.28**) | -12.62% (-1.53) | Honest result: turnover fees hurt active switching |

---

## 3. System Architecture Diagram

```mermaid
flowchart TB
    subgraph Sources["Market Data Sources"]
        CSV["Historical KSE-100 CSV\n(2008-2023)"]
        PSX["Live PSX Data Portal\n(psx-data-reader + fallback cache)"]
    end

    subgraph DataLayer["Stage 1: Data & Feature Layer"]
        ING["Ingestion & Merge\nsrc/ingestion/pipeline.py"]
        VAL["OHLCV Validation & Repair\nsrc/ingestion/validation.py"]
        FEAT["Causal Feature Engine\n26 Stock / 14 Index Features\n5-Day Embargo Split"]
    end

    subgraph MLLayer["Stage 2: Multi-Task ML & Registry"]
        MODELS["7 ML Task Families\nTS · Clf · Reg · Clu · PCA · Assoc · Rec"]
        BT["Walk-Forward Backtester\nsrc/backtest/engine.py"]
        REG["Versioned Model Registry\nmodels/<task>/latest.json"]
        EXP["Experiment Logger\nexperiments/results.csv"]
    end

    subgraph Quality["Stage 3-4: Quality & Orchestration"]
        EVID["Evidently ML Quality Gates\nIntegrity · Drift · Thresholds"]
        PREF["Prefect Orchestrator\nflows/alphaflow_pipeline.py"]
        DISC["Discord Webhook Alerts"]
    end

    subgraph Serving["Stage 3 & 5: Containerized Serving"]
        API["FastAPI Service (12+ Endpoints)\nsrc/api/main.py"]
        UI["Interactive Live-Demo Dashboard\nGET / (Zero-CDN Offline HTML/JS)"]
    end

    CSV --> ING
    PSX --> ING
    ING --> VAL --> FEAT --> MODELS
    MODELS --> BT
    MODELS --> REG
    MODELS --> EXP
    FEAT --> EVID
    MODELS --> EVID
    PREF -.->|"Orchestrates & Retries"| ING
    PREF -.->|"Runs & Gates"| EVID
    PREF --> DISC
    REG --> API
    API --> UI
```

---

## 4. Containerization Workflow Diagram

AlphaFlow uses a **multi-stage slim `Dockerfile`** (`python:3.11-slim`, non-root user `alphaflow`, built-in Python `HEALTHCHECK` on `/health`, pre-seeded sample models for instant zero-config startup) plus an optional **`docker-compose.yml`** orchestrating **FastAPI + Prefect Server + PostgreSQL**.

```mermaid
flowchart LR
    SRC["Source Code\nsrc/ + flows/ + data/sample/"] --> BUILD["Stage 1: Builder\npython:3.11-slim\npip install --prefix=/install"]
    BUILD --> RUNTIME["Stage 2: Runtime\nCopy /install + non-root user\nPre-train sample models"]
    RUNTIME --> IMG["Docker Image\nghcr.io/repo:latest"]
    IMG --> HC["HEALTHCHECK\nGET /health == 200 OK"]

    subgraph Compose["docker-compose.yml Stack"]
        PG["postgres:16-alpine\n(Prefect DB)"]
        PREF_SRV["prefect-server\nPort 4200"]
        API_SVC["alphaflow-api\nPort 8000 (API + UI)"]
        PG --> PREF_SRV --> API_SVC
    end

    IMG --> Compose
```

---

## 5. CI/CD Pipeline Diagram & Explanation

GitHub Actions automates continuous integration, scheduled/manual training, and gated continuous delivery via three workflows in `.github/workflows/`:

- **`ci.yml` (Continuous Integration):** Triggered on every push/PR to `main`. Runs `ruff check src tests flows`, offline data/model/API/Prefect unit tests, and `pytest tests/test_ml_checks.py` (Evidently integrity, drift, and metric thresholds). Any failure exits non-zero and blocks merging.
- **`train.yml` (Model Training Trigger):** Triggered manually (`workflow_dispatch` with `sample` or `full` mode) or on weekday schedule (`30 12 * * 1-5` UTC = 17:30 PKT after PSX close). Runs the Prefect pipeline, verifies Evidently gates, and uploads trained model artifacts & `experiments/results.csv`.
- **`cd.yml` (Continuous Delivery):** Gated on `quality-gate` passing all lint, unit, and Evidently ML checks. Builds the Docker image via Buildx, runs a live container smoke test verifying `/health` (`status: ok`) and `/` dashboard, and pushes versioned tags (`:latest` and `:<sha>`) to GHCR.

```mermaid
flowchart TD
    PUSH["Git Push / PR to main"] --> CI["ci.yml: Ruff Lint + Unit Tests"]
    CI --> MLTEST["Evidently ML Quality Gates\n(test_ml_checks.py)"]
    MLTEST -->|"Fail (Non-Zero Exit)"| BLOCK["Block Merge / Deployment"]
    MLTEST -->|"Pass"| CD["cd.yml: Docker Buildx Image"]
    CD --> SMOKE["Container Smoke Test\nGET /health & GET /"]
    SMOKE -->|"Pass"| GHCR["Push to GHCR\n:latest & :<git-sha>"]

    SCHED["Weekday Cron / Manual Dispatch"] --> TRAIN["train.yml: Prefect Pipeline"]
    TRAIN --> MLTEST2["Evidently Gate Verification"] --> ART["Upload Model Artifacts"]
```

---

## 6. Prefect Orchestration Flow Diagram

Implemented in `flows/alphaflow_pipeline.py` with task-level retries (`retries=1..3`, `retry_delay_seconds=5..10`), Evidently quality gating, and Discord webhook notifications (`flows/notifications.py`).

```mermaid
flowchart LR
    T1["1. ingest-market-data\n(retries=3, delay=10s)"] --> T2["2. validate-market-data\n(retries=2, delay=5s)"]
    T2 --> T3["3. build-causal-features\n(retries=2, delay=5s)"]
    T3 --> T4["4. train-all-ml-models\n(retries=2, delay=10s)"]
    T4 --> T5["5. evaluate-and-gate-models\n(Evidently + Thresholds)"]
    T5 -->|"All Gates Pass"| T6["6. promote-model-versions\n(Verify latest.json x8)"]
    T6 --> OK["Discord Success Alert"]
    T5 -->|"Gate Fails"| FAIL["Discord Failure Alert\n& Abort Promotion"]
```

---

## 7. Complete Methodology Flow Diagram

```mermaid
flowchart TD
    A["1. Domain Selection\nEconomics & Finance (PSX KSE-100)"] --> B["2. Data Ingestion & Cleaning\nHistorical CSV + Live PSX API\nSchema Fix · OHLC Repair · CA Exclusion"]
    B --> C["3. Strictly Causal Feature Engineering\n26 Stock Features · 14 Index Features\nLiquidity Filter (77/100) · 5-Day Embargo"]
    C --> D["4. Multi-Task Model Training\n7 ML Families: Baseline vs Improved\nVersioned Artifact Registry"]
    D --> E["5. Honest Evaluation & Backtesting\nWalk-Forward Weekly Top-N (25 bps)\nMonte Carlo & Simple Rule Benchmarks"]
    E --> F["6. Automated ML Testing (Evidently)\nData Integrity · Feature Drift · Metric Floors"]
    F --> G["7. Serving & Live Demo UI\nFastAPI (12+ Endpoints) + Offline Dashboard\nJSON · Numeric Features · CSV Batch Upload"]
    G --> H["8. MLOps Productionization\nPrefect Orchestration · Docker Compose\nGitHub Actions CI/CD to GHCR"]
```

---

## 8. Final Observations, Limitations & Future Work

### Key Observations
- **Volatility is far more predictable than short-term price direction:** `RandomForestRegressor` consistently outperformed both `NaiveMeanBaseline` and `DecisionTreeRegressor` on 5-day volatility RMSE (`0.1474` vs `0.1522` / `0.1577`), whereas 5-day direction classification hovered near chance (`~0.50` ROC-AUC) and daily KSE-100 forecasting remained close to naive persistence.
- **Engineering rigor prevents false confidence:** Enforcing a 5-day embargo gap, excluding unadjusted stock splits, modeling 25 bps trading costs, and comparing against passive buy-and-hold shows honestly that high-turnover weekly switching does not beat passive KSE-100 buy-and-hold net of fees.
- **MLOps automation ensures reproducibility:** Combining frozen `data/sample/` fixtures, pure-CPU models, Evidently quality gates, Prefect retries, Docker multi-stage builds, and GitHub Actions CI/CD makes the entire system reproducible from a clean clone in minutes.

### Limitations
1. **Survivorship Bias:** Today's KSE-100 constituent list (Dec 2026) is applied historically back to 2016; delisted or demoted firms are absent.
2. **Price-Only Returns:** Public PSX OHLCV feeds omit cash dividends, which are significant in Pakistani banking, fertilizer, and E&P sectors.
3. **Single 16-Month Test Window:** One out-of-sample test window (`2025-07` to `2026-11`) is insufficient to claim long-term market outperformance.
4. **End-of-Day Granularity:** Uses daily OHLCV bars only, not intraday order-book ticks or corporate fundamental filings.

### Future Work
- Integrate **corporate fundamental & macroeconomic features** (SBP policy rate, PKR/USD exchange rate, CPI inflation, dividend yield, P/E ratios).
- Implement **rolling/expanding multi-window walk-forward retraining** across multiple market cycles.
- Add **Prometheus + Grafana** latency/drift dashboards alongside Prefect and Evidently HTML artifact reporting.
- Incorporate **turnover-penalized portfolio optimization** (e.g., mean-variance or rank-buffer rules) to reduce weekly transaction-cost drag.

For detailed model-by-model observations, see [docs/OBSERVATIONS.md](OBSERVATIONS.md). For clean-clone setup commands, see [docs/RUN.md](RUN.md).
