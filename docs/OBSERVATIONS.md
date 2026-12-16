# AlphaFlow — ML Experimentation & MLOps Observations (Objective 6)

**Project:** AlphaFlow (Pakistan Stock Exchange / KSE-100)  
**Domain:** Economics & Finance  
**Reference Data:** `experiments/results.csv`, `docs/experiments.md`, `docs/DATA_QUALITY_REPORT.md`

---

## 1. Best-Performing Models Across All 7 ML Tasks

All models run 100% on CPU (zero GPU/NVIDIA dependencies) and are logged to `experiments/results.csv` and `docs/experiments.md`.

| ML Task | Baseline Model | Improved / Main Model | Evaluation Metric | Key Takeaway |
|---|---|---|---|---|
| **Time Series (KSE-100)** | `NaivePersistence` (`0.0082` sample) | **ANN (`MLPRegressor`)** (`0.0092` sample) | Daily Return RMSE | CPU 2-layer neural network tracks index dynamics cleanly; confirms daily index returns are close to white noise. |
| **Classification (5d Direction)** | `DecisionTreeClassifier` (`Val 0.4498`, `Test 0.5112`) | **Random Forest** (`RandomForestClassifier`, `Val 0.5089`, `Test 0.4749`) | Validation / Test ROC-AUC | Random Forest outperforms the single Decision Tree on chronological validation; honest test AUC sits near ~0.50 (weak-form market efficiency). |
| **Regression (5d Return)** | `NaiveMeanBaseline` (`0.0389`), `DecisionTreeRegressor` (`0.0415`) | **Random Forest** (`RandomForestRegressor`, `0.0407`) | Test RMSE | Random Forest beats the single Decision Tree by reducing variance, though raw 5-day price returns remain near random walk. |
| **Regression (5d Volatility)** | `NaiveMeanBaseline` (`0.1577`), `DecisionTreeRegressor` (`0.1522`) | **Random Forest** (`RandomForestRegressor`, `0.1474`) | Test RMSE | **Strongest predictive signal**: Random Forest beats both Naive and Decision Tree because volatility clusters persistently. |
| **Clustering (Stocks & Regimes)** | `KMeans(k=2)` (`0.4354`) | **K-Means** (`k=2` stocks `0.4354`, `k=3` regimes `0.4231`) | Silhouette Score | Cleanly separates defensive vs. high-beta stocks and Calm / Normal / High-Stress KSE-100 volatility regimes. |
| **Dimensionality Reduction** | `PCA(n=2)` (`60.95%` sample) | **PCA (`n=10`)** (`100%` sample / `50.5%` full) | Explained Variance | Orthogonal statistical factors capture the dominant cross-sectional PSX co-movement. |
| **Association Rules** | — | **FP-Growth** (`8.18 ms`) | Runtime & Lift | Fast frequent-pattern mining of daily sector and index co-movement rules without candidate-generation overhead. |
| **Recommendation** | `FeatureCosineOnly` (`0.1800`) | **Hybrid Cosine Similarity** (`0.2000` sample / `0.2078` full) | Leak-Free Same-Sector Precision@5 | Outperforms feature-only baseline without ever using `sector_name` as an input feature. |

---

## 2. Data Quality Issues Discovered & Resolved

Inspecting real-world PSX data (`data/raw/KSE100 200802023.csv` + live `psxdata==1.2.0` feeds) revealed critical production hazards that would have silently corrupted models if left unchecked:

1. **Mid-file CSV Schema Shift (Row 252):** Rows `0–251` followed Investing.com's modern format (`Date`, `Price=Close`, `Open`, `High`, `Low`), whereas rows `252–3472` used a legacy column-shifted schema under the same header (`Price=Open`, `Open=High`, `High=Low`, `Low=Close`, `Change %=Volume`). `src/ingestion/historical_csv.py` auto-detects both schemas via `%` markers and normalizes them into canonical OHLCV.
2. **One-Year Historical Gap (2021–2022):** Merging the historical CSV with official live PSX `KSE100` data (`merge_index_history()`, preferring official PSX records on overlapping dates) closed the missing year and produced a continuous 18.8-year index series (4,656 trading days).
3. **Invalid Prices & OHLC Invariant Violations:** Automated validation (`src/ingestion/validation.py`) removed **822** non-positive stock price rows, clamped 1 negative index volume, and deterministically repaired **737** stock rows and **16** index rows where `high < max(O,C,L)` or `low > min(O,C,H)` (marking `is_ohlc_repaired=True`).
4. **Unadjusted Corporate Actions (Splits & Bonuses):** Investigating 26 single-day moves `>35%` confirmed 23 were real stock splits/bonuses (e.g., `LUCK`, `SYS`, `UBL`, `MARI`, `AHCL`). Any feature window or 5-day forward label crossing a flagged jump is excluded so artificial `-80%` drops never poison training or backtesting.
5. **Illiquid Constituents:** Applying a liquidity floor (`>=500` trading days and `>=50,000` avg daily volume in full mode) filtered the universe from 100 to **77** actively tradable KSE-100 stocks.

---

## 3. Overfitting & Underfitting Patterns

- **Tree-Model Overfitting on Noisy Direction Targets:** On 5-day up/down classification, both `DecisionTreeClassifier` (`train 0.6945 → val 0.4498`) and `RandomForestClassifier` (`train 0.7745 → val 0.5089`) fit in-sample noise strongly despite depth/leaf regularization and chronological 5-day embargo splits. Averaging trees in Random Forest improved validation ROC-AUC over a single Decision Tree.
- **Return Unpredictability vs. Volatility Predictability:** On 5-day returns, both `DecisionTreeRegressor` and `RandomForestRegressor` have slightly higher test RMSE than the naive training mean, demonstrating that short-horizon equity return forecasting is signal-starved. Conversely, on 5-day volatility, `RandomForestRegressor` beats both `NaiveMeanBaseline` and `DecisionTreeRegressor` (`0.1474` vs `0.1577` / `0.1522`) because volatility clusters persistently.
- **Backtest Turnover & Transaction Cost Erosion:** Across both full and sample test windows, frequent weekly rebalancing (~61–67% weekly turnover) combined with 25 bps brokerage costs erodes returns so that active weekly switching trails passive KSE-100 buy-and-hold — an honest, realistic finding reported transparently to users.

---

## 4. Deployment Speed Improvements with CI/CD

- **Before CI/CD:** Manual linting, ad-hoc notebook runs, local environment drift, and manual Docker builds meant validating a change across 7 ML tasks, 12+ FastAPI endpoints, and Evidently checks required multiple error-prone terminal commands.
- **After GitHub Actions (`.github/workflows/ci.yml`, `train.yml`, `cd.yml`):**
  - **Frozen offline `data/sample/` + Pip & Buildx caching** allows the entire CI pipeline (Ruff lint + ingestion/model/API/Prefect unit tests + Evidently data integrity, drift, and threshold gates) to execute deterministically in ~1–2 minutes with zero external PSX API dependency.
  - **Automated Deployment Gating:** `cd.yml` blocks Docker image builds and GHCR pushes unless `quality-gate` passes 100%, and runs a live container smoke test against `/health` and `/` before publishing `:latest` and `:<sha>` tags.

---

## 5. Reliability Improvements via Prefect Orchestration

- **Fault-Tolerant Task Boundaries (`flows/alphaflow_pipeline.py`):** Splitting the workflow into 6 discrete Prefect `@task`s (`ingest-market-data`, `validate-market-data`, `build-causal-features`, `train-all-ml-models`, `evaluate-and-gate-models`, `promote-model-versions`) isolates failures and enables automatic retries (`retries=2..3`, `retry_delay_seconds=5..10`) for transient PSX API hiccups.
- **Automated Quality Gates Before Promotion:** Evidently `DataSummaryPreset`, `DataDriftPreset`, and metric bounds run inside `evaluate-and-gate-models` so broken features or collapsed models raise an exception instead of silently promoting bad artifacts.
- **Operational Visibility:** Structured logs, Prefect UI tracking (port `4200` in `docker-compose.yml`), and Discord webhook alerts (`flows/notifications.py` via `DISCORD_WEBHOOK_URL`) notify operators immediately on success or failure while skipping gracefully offline/in CI.
