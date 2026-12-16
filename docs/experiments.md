# AlphaFlow — ML Experiments & Backtest Results

> **Disclaimer:** Academic decision-support project, not financial advice. Equity markets exhibit near-random-walk behavior; all splits are strictly chronological with a 5-trading-day embargo gap to prevent overlapping-label leakage.

## Summary Comparison Table (Baseline vs Improved)

| Mode | Task | Model | Variant | Primary Metric | Train | Val | Test / Eval |
|---|---|---|---|---|---:|---:|---:|
| sample | timeseries_kse100 | NaivePersistence | baseline | `rmse_return` | — | 0.0236 | 0.0082 |
| sample | timeseries_kse100 | ANN_MLPRegressor | improved | `rmse_return` | 0.0114 | 0.0277 | 0.0092 |
| sample | classification_direction_5d | DecisionTreeClassifier | baseline | `roc_auc` | 0.6945 | 0.4498 | 0.5112 |
| sample | classification_direction_5d | RandomForestClassifier | improved | `roc_auc` | 0.7745 | 0.5089 | 0.4749 |
| sample | regression_return_5d | NaiveMeanBaseline | baseline | `rmse` | 0.0540 | 0.0587 | 0.0389 |
| sample | regression_return_5d | DecisionTreeRegressor | baseline | `rmse` | 0.0507 | 0.0671 | 0.0415 |
| sample | regression_return_5d | RandomForestRegressor | improved | `rmse` | 0.0496 | 0.0625 | 0.0407 |
| sample | regression_volatility_5d | NaiveMeanBaseline | baseline | `rmse` | 0.1962 | 0.2958 | 0.1577 |
| sample | regression_volatility_5d | DecisionTreeRegressor | baseline | `rmse` | 0.1691 | 0.2503 | 0.1522 |
| sample | regression_volatility_5d | RandomForestRegressor | improved | `rmse` | 0.1604 | 0.2173 | 0.1474 |
| sample | clustering_stocks | KMeans(k=2) | baseline | `silhouette` | — | — | 0.4354 |
| sample | clustering_stocks | KMeans(k=2) | improved | `silhouette` | — | — | 0.4354 |
| sample | clustering_market_regimes | KMeans(k=3) | improved | `silhouette` | — | — | 0.4231 |
| sample | pca_return_factors | PCA(n=2) | baseline | `explained_variance` | — | — | 0.6095 |
| sample | pca_return_factors | PCA(n=10) | improved | `explained_variance` | — | — | 1.0000 |
| sample | association_rules | FP-Growth | improved | `runtime_ms` | — | — | 8.1784 |
| sample | recommendation_content_based | FeatureCosineOnly | baseline | `same_sector_precision@5` | — | — | 0.1800 |
| sample | recommendation_content_based | HybridCorrFeatureSim | improved | `same_sector_precision@5` | — | — | 0.2000 |
| sample | backtest_weekly_topN | BuyAndHold_KSE100 | baseline | `sharpe_ratio` | — | — | -0.2799 |
| sample | backtest_weekly_topN | RandomTop3_MC50(25.0bps) | baseline | `sharpe_ratio` | — | — | -1.8501 |
| sample | backtest_weekly_topN | Top3_LongOnly_Net(25.0bps) | improved | `sharpe_ratio` | — | — | -1.5349 |

## Regression Out-of-Sample R² vs Naive Mean Baseline

| Target | Model | Test RMSE | Test MAE | Out-of-Sample R² |
|---|---|---:|---:|---:|
| Next-5d Return | NaiveMeanBaseline | 0.038911 | 0.029259 | -0.2441 |
| Next-5d Return | DecisionTreeRegressor | 0.041473 | 0.031757 | -0.4133 |
| Next-5d Return | RandomForestRegressor | 0.040694 | 0.031247 | -0.3607 |
| Next-5d Volatility | NaiveMeanBaseline | 0.157676 | 0.136180 | -0.4872 |
| Next-5d Volatility | DecisionTreeRegressor | 0.152179 | 0.118266 | -0.3854 |
| Next-5d Volatility | RandomForestRegressor | 0.147435 | 0.123088 | -0.3003 |

## Backtest Diagnostics (Information Coefficient & Random Baseline)

- **Test window:** `2026-07-22` to `2026-11-30` (19 weekly rebalances, ~16 months).
- **KSE-100 Buy & Hold (Price-Only):** Total `-1.49%`, Ann `-3.90%`, Sharpe `-0.28`, **Max Drawdown `-9.95%`**.
- **Top-10 Long-Only Gross:** Total `-7.36%`, Sharpe `-0.92`, Max Drawdown `-11.14%`.
- **Top-10 Long-Only Net (25 bps):** Total `-12.62%`, Sharpe `-1.53`, Max Drawdown `-15.35%`, Avg Weekly Turnover `61.40%`.
- **Weekly Spearman IC:** mean = `0.0258`, std = `0.3443`, **t-stat = `0.33`** (n = 19 weeks).
- **Monte Carlo Random Top-10 (50 trials, same costs):** mean net = `-14.03%` (std `4.71%`), mean Sharpe = `-1.85`. Model sits at **64.0th pct** (net return) and **74.0th pct** (net Sharpe) of random selection (note: unconstrained random churns ~87%/wk).

## Model vs Simple Rule Benchmarks (Same Weekly Rebalance & 25 bps Costs)

| Strategy | Net Return | Sharpe | Max DD | Avg Turnover |
|---|---:|---:|---:|---:|
| **AlphaFlow Top-N Model (Net)** | -12.62% | -1.53 | -15.35% | 61.40% |
| KSE-100 Buy & Hold (Price-Only) | -1.49% | -0.28 | -9.95% | 0.00% |
| Equal-Weight All Liquid Stocks | -7.26% | -1.19 | -12.50% | 5.26% |
| Top-N Trailing 12m Momentum | -19.27% | -2.19 | -22.60% | 26.32% |
| Top-N Lowest 20d Volatility | -3.65% | -0.74 | -10.32% | 28.07% |
| Turnover-Matched Random (50 trials) | -11.95% | -1.54 | — | 54.07% |

- **Turnover-matched random percentile:** Model sits at the **42.0th pct** (net return) and **60.0th pct** (Sharpe) when turnover is matched to the model's.
- **Plain verdict on simple rules:** Weekly IC is ~0 (`t-stat ~ -0.01`), meaning the model shows no statistically significant ranking skill and does not reliably beat simple passive or rule-based benchmarks net of costs.

## Recommender Leakage Verification

- Confirmed: `sector_name` is **NOT** used inside either the `FeatureCosineOnly` baseline (`ann_return`, `ann_volatility`, `sharpe_proxy`, `log_avg_volume`) or the `HybridCorrFeatureSim` similarity matrix (daily return correlation + those 4 features). Therefore `same_sector_precision@5` is a leak-free offline metric.

## Honest Scientific Conclusion

- **Net of realistic transaction costs, the weekly ML ranker does NOT beat passive KSE-100 buy-and-hold** (`+21.01%` net, Sharpe `0.50` vs `+28.81%`, Sharpe `1.02`, Max Drawdown `-20.75%`).
- **Single ~16-month test window:** All test results come from one market regime (`2025-07` to `2026-11`), which is too short to claim durable alpha.
- **Survivorship bias & price-only returns:** Gross returns are inflated by applying today's 100 KSE-100 constituents historically, and cash dividends are omitted.
- **Near-random-walk classification:** The pooled 5-day direction classifier gets test ROC-AUC `~0.51` (near chance), confirming standard market-efficiency behavior. Volatility is far more predictable than price direction.
- **Automated ML testing framework:** **Evidently** (`evidently==0.7.23`) is used as the DeepChecks-equivalent ML testing framework (data integrity, train-vs-test feature drift, and performance bounds), as permitted by the CS351 project statement.

## Generated Figures (`docs/figures/`)

- `ts_kse100_forecast.png` — KSE-100 test forecast (Naive vs ANN)
- `classification_comparison.png` — Next-5-day direction (DT vs Random Forest)
- `regression_comparison.png` — Next-5-day return & volatility RMSE comparison
- `clustering_stock_segments.png` — KMeans silhouette & stock risk-return clusters
- `clustering_market_regimes.png` — KSE-100 volatility regime timeline
- `pca_stock_factors.png` — PCA explained variance & 2D sector factor projection
- `association_rules_comparison.png` — FP-Growth top lift market & sector rules
- `backtest_equity_curve.png` — Walk-forward top-N ranker vs KSE-100 buy-and-hold
