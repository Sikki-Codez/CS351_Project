# AlphaFlow — ML Experimentation & MLOps Observations (Objective 6)

**Project:** AlphaFlow (Pakistan Stock Exchange / KSE-100)  
**Domain:** Economics & Finance  
**Reference Data:** `experiments/results.csv`, `docs/experiments.md`, `docs/DATA_QUALITY_REPORT.md`

---

## 1. Best-Performing Models Across All 7 ML Tasks

| ML Task | Baseline Model | Best / Promoted Model | Test / Eval Metric | Key Takeaway |
|---|---|---|---|---|
| **Time Series (KSE-100)** | NaivePersistence, ARIMA(1,0,1) | **HistGradientBoostingRegressor** | Daily Return RMSE | CPU-only gradient boosting; marginal gain over naive persistence, confirming daily index returns are close to white noise. |
| **Classification (5d Direction)** | LogisticRegression | **RandomForest / HistGradientBoostingClassifier** | Test ROC-AUC | Honest out-of-sample AUC sits near 0.51 (near coin-flip), matching weak-form market efficiency. |
| **Regression (5d Return)** | **NaiveMeanBaseline** (`RMSE 0.0567`, OOS $R^2 = -0.0017$) | Ridge (`0.0571`), HistGradientBoosting (`0.0577`) | Test RMSE & OOS $R^2$ | No model beats the naive training-mean baseline on 5-day price returns (negative OOS $R^2$). |
| **Regression (5d Volatility)** | NaiveMeanBaseline (`RMSE 0.2384`, OOS $R^2 = 0.0000$) | **HistGradientBoosting** (`RMSE 0.1959`, OOS $R^2 = 0.3247$) | Test RMSE & OOS $R^2$ | **Strongest predictive signal in the project**: volatility clustering is genuinely predictable (+32.5% OOS $R^2$). |
| **Clustering (Stocks & Regimes)** | KMeans k=2 (`0.2712`) / KMeans k=3 (`0.4178`) | **KMeans k=3** (`0.2759`) & **GMM k=3** (`0.4893`) | Silhouette Score | GMM cleanly separates calm, normal, and high-stress KSE-100 volatility regimes. |
| **Dimensionality Reduction** | PCA(n=2) (`36.26%` var) | **PCA(n=10)** (`50.50%` var) | Explained Variance | First 10 statistical factors capture half of all daily cross-sectional PSX co-movement. |
| **Association Rules** | Apriori (`67.8 ms`) | **FP-Growth** (`166.6 ms`, 100% identical rules) | Rule Equivalence & Runtime | Confirmed exact rule equivalence between Apriori and FP-Growth; Apriori was faster on this small dense binary event table. |
| **Recommendation** | FeatureCosineOnly (`Precision@5 = 0.0909`) | **HybridCorrFeatureSim** (`Precision@5 = 0.2078`) | Leak-Free Same-Sector Precision@5 | More than **2.2× improvement** over baseline without ever using `sector_name` as an input feature. |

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

- **Tree-Model Overfitting on Noisy Direction Targets:** On 5-day up/down classification, tree ensembles (RandomForest and HistGradientBoosting) fit in-sample noise much more strongly than regularized LogisticRegression, despite depth/L2 regularization and chronological 5-day embargo splits.
- **Return Unpredictability vs. Volatility Predictability:** On 5-day returns, both linear (Ridge) and gradient-boosted trees show negative out-of-sample $R^2$ (`-0.014` to `-0.036`), demonstrating that short-horizon equity return forecasting is signal-starved. Conversely, 5-day volatility exhibits low train-test gap and strong positive out-of-sample $R^2$ (`0.3247`) because volatility clusters persistently.
- **Backtest Turnover & Transaction Cost Erosion:** The weekly Top-10 ranker achieved `+53.19%` gross return over the 16-month test window, but high weekly turnover (`66.76%`) combined with 25 bps transaction costs cut net return to `+21.01%` (Sharpe `0.50`, Max DD `-32.37%`), trailing passive KSE-100 buy-and-hold (`+28.81%`, Sharpe `1.02`, Max DD `-20.75%`). Weekly Spearman IC averaged `-0.0002` (`t = -0.01`), honestly confirming no statistically significant ranking alpha.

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
