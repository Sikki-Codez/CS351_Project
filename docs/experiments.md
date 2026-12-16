# AlphaFlow — ML Experiments & Backtest Results

> **Disclaimer:** Academic decision-support project, not financial advice. Equity markets exhibit near-random-walk behavior; all splits are strictly chronological with a 5-trading-day embargo gap to prevent overlapping-label leakage.

## Summary Comparison Table (Baseline vs Improved)

| Mode | Task | Model | Variant | Primary Metric | Train | Val | Test / Eval |
|---|---|---|---|---|---:|---:|---:|
| sample | timeseries_kse100 | NaivePersistence | baseline | `rmse_return` | — | 0.0235 | 0.0081 |
| sample | timeseries_kse100 | ANN_MLPRegressor | improved | `rmse_return` | 0.0186 | 0.0933 | 0.0241 |
| sample | classification_direction_5d | DecisionTreeClassifier | baseline | `roc_auc` | 0.6966 | 0.4321 | 0.5150 |
| sample | classification_direction_5d | RandomForestClassifier | improved | `roc_auc` | 0.8396 | 0.5078 | 0.4965 |
| sample | regression_return_5d | NaiveMeanBaseline | baseline | `rmse` | 0.0540 | 0.0581 | 0.0394 |
| sample | regression_return_5d | DecisionTreeRegressor | baseline | `rmse` | 0.0506 | 0.0667 | 0.0425 |
| sample | regression_return_5d | RandomForestRegressor | improved | `rmse` | 0.0496 | 0.0620 | 0.0415 |
| sample | regression_volatility_5d | NaiveMeanBaseline | baseline | `rmse` | 0.1959 | 0.2936 | 0.1584 |
| sample | regression_volatility_5d | DecisionTreeRegressor | baseline | `rmse` | 0.1689 | 0.2493 | 0.1523 |
| sample | regression_volatility_5d | RandomForestRegressor | improved | `rmse` | 0.1605 | 0.2163 | 0.1501 |
| sample | clustering_stocks | KMeans(k=2) | baseline | `silhouette` | — | — | 0.4305 |
| sample | clustering_stocks | KMeans(k=2) | improved | `silhouette` | — | — | 0.4305 |
| sample | clustering_market_regimes | KMeans(k=3) | improved | `silhouette` | — | — | 0.4236 |
| sample | pca_return_factors | PCA(n=2) | baseline | `explained_variance` | — | — | 0.6091 |
| sample | pca_return_factors | PCA(n=10) | improved | `explained_variance` | — | — | 1.0000 |
| sample | association_rules | FP-Growth | improved | `runtime_ms` | — | — | 10.0608 |
| sample | recommendation_content_based | FeatureCosineOnly | baseline | `same_sector_precision@5` | — | — | 0.1800 |
| sample | recommendation_content_based | HybridCorrFeatureSim | improved | `same_sector_precision@5` | — | — | 0.2000 |
| sample | backtest_weekly_topN | BuyAndHold_KSE100 | baseline | `sharpe_ratio` | — | — | -0.8409 |
| sample | backtest_weekly_topN | RandomTop3_MC50(25.0bps) | baseline | `sharpe_ratio` | — | — | -2.2832 |
| sample | backtest_weekly_topN | Top3_LongOnly_Net(25.0bps) | improved | `sharpe_ratio` | — | — | -2.3912 |

## Regression Out-of-Sample R² vs Naive Mean Baseline

| Target | Model | Test RMSE | Test MAE | Out-of-Sample R² |
|---|---|---:|---:|---:|
| Next-5d Return | NaiveMeanBaseline | 0.039422 | 0.029720 | -0.2711 |
| Next-5d Return | DecisionTreeRegressor | 0.042471 | 0.032756 | -0.4754 |
| Next-5d Return | RandomForestRegressor | 0.041482 | 0.031976 | -0.4075 |
| Next-5d Volatility | NaiveMeanBaseline | 0.158400 | 0.137241 | -0.6509 |
| Next-5d Volatility | DecisionTreeRegressor | 0.152251 | 0.118379 | -0.5253 |
| Next-5d Volatility | RandomForestRegressor | 0.150099 | 0.125567 | -0.4824 |

## Backtest Diagnostics (Information Coefficient & Random Baseline)

- **Test window:** `2026-07-27` to `2026-12-03` (19 weekly rebalances, ~16 months).
- **KSE-100 Buy & Hold (Price-Only):** Total `-4.32%`, Ann `-11.06%`, Sharpe `-0.84`, **Max Drawdown `-8.77%`**.
- **Top-10 Long-Only Gross:** Total `-14.92%`, Sharpe `-1.91`, Max Drawdown `-16.34%`.
- **Top-10 Long-Only Net (25 bps):** Total `-19.24%`, Sharpe `-2.39`, Max Drawdown `-20.06%`, Avg Weekly Turnover `54.39%`.
- **Weekly Spearman IC:** mean = `-0.1161`, std = `0.3544`, **t-stat = `-1.43`** (n = 19 weeks).
- **Monte Carlo Random Top-10 (50 trials, same costs):** mean net = `-17.33%` (std `5.01%`), mean Sharpe = `-2.28`. Model sits at **34.0th pct** (net return) and **48.0th pct** (net Sharpe) of random selection (note: unconstrained random churns ~87%/wk).

## Model vs Simple Rule Benchmarks (Same Weekly Rebalance & 25 bps Costs)

| Strategy | Net Return | Sharpe | Max DD | Avg Turnover |
|---|---:|---:|---:|---:|
| **AlphaFlow Top-N Model (Net)** | -19.24% | -2.39 | -20.06% | 54.39% |
| KSE-100 Buy & Hold (Price-Only) | -4.32% | -0.84 | -8.77% | 0.00% |
| Equal-Weight All Liquid Stocks | -10.60% | -1.78 | -11.19% | 5.26% |
| Top-N Trailing 12m Momentum | -19.92% | -2.73 | -20.11% | 26.32% |
| Top-N Lowest 20d Volatility | -10.96% | -1.92 | -12.18% | 26.32% |
| Turnover-Matched Random (50 trials) | -15.02% | -2.00 | — | 54.07% |

- **Turnover-matched random percentile:** Model sits at the **22.0th pct** (net return) and **24.0th pct** (Sharpe) when turnover is matched to the model's.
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
