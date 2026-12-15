# AlphaFlow — ML Experiments & Backtest Results

> **Disclaimer:** Academic decision-support project, not financial advice. Equity markets exhibit near-random-walk behavior; all splits are strictly chronological with a 5-trading-day embargo gap to prevent overlapping-label leakage.

## Summary Comparison Table (Baseline vs Improved)

| Mode | Task | Model | Variant | Primary Metric | Train | Val | Test / Eval |
|---|---|---|---|---|---:|---:|---:|
| full | timeseries_kse100 | NaivePersistence | baseline | `rmse_return` | — | 0.0101 | 0.0144 |
| full | timeseries_kse100 | ARIMA(1,0,1) | baseline | `rmse_return` | — | 0.0101 | 0.0146 |
| full | timeseries_kse100 | XGBoostRegressor | improved | `rmse_return` | 0.0106 | 0.0100 | 0.0143 |
| full | classification_direction_5d | LogisticRegression | baseline | `roc_auc` | 0.5564 | 0.5220 | 0.5104 |
| full | classification_direction_5d | RandomForest | improved | `roc_auc` | 0.6596 | 0.5199 | 0.4897 |
| full | classification_direction_5d | XGBoostClassifier | improved | `roc_auc` | 0.6934 | 0.5069 | 0.5165 |
| full | regression_return_5d | NaiveMeanBaseline | baseline | `rmse` | 0.0602 | 0.0668 | 0.0567 |
| full | regression_return_5d | Ridge | baseline | `rmse` | 0.0596 | 0.0666 | 0.0571 |
| full | regression_return_5d | HistGradientBoosting | improved | `rmse` | 0.0556 | 0.0673 | 0.0577 |
| full | regression_return_5d | XGBoostRegressor | improved | `rmse` | 0.0570 | 0.0670 | 0.0576 |
| full | regression_volatility_5d | NaiveMeanBaseline | baseline | `rmse` | 0.2131 | 0.2537 | 0.2384 |
| full | regression_volatility_5d | Ridge | baseline | `rmse` | 0.1848 | 0.2309 | 0.2002 |
| full | regression_volatility_5d | HistGradientBoosting | improved | `rmse` | 0.1772 | 0.2281 | 0.1959 |
| full | regression_volatility_5d | XGBoostRegressor | improved | `rmse` | 0.1796 | 0.2283 | 0.1967 |
| full | clustering_stocks | KMeans(k=2) | baseline | `silhouette` | — | — | 0.2712 |
| full | clustering_stocks | KMeans(k=3) | improved | `silhouette` | — | — | 0.2759 |
| full | clustering_market_regimes | KMeans(k=3) | baseline | `silhouette` | — | — | 0.4178 |
| full | clustering_market_regimes | GaussianMixture(k=3) | improved | `silhouette` | — | — | 0.4893 |
| full | pca_return_factors | PCA(n=2) | baseline | `explained_variance` | — | — | 0.3626 |
| full | pca_return_factors | PCA(n=10) | improved | `explained_variance` | — | — | 0.5050 |
| full | association_rules | Apriori | baseline | `runtime_ms` | — | — | 67.8200 |
| full | association_rules | FP-Growth | improved | `runtime_ms` | — | — | 166.6480 |
| full | recommendation_content_based | FeatureCosineOnly | baseline | `same_sector_precision@5` | — | — | 0.0909 |
| full | recommendation_content_based | HybridCorrFeatureSim | improved | `same_sector_precision@5` | — | — | 0.2078 |
| full | backtest_weekly_topN | BuyAndHold_KSE100 | baseline | `sharpe_ratio` | — | — | 1.0156 |
| full | backtest_weekly_topN | RandomTop10_MC500(25.0bps) | baseline | `sharpe_ratio` | — | — | -0.3878 |
| full | backtest_weekly_topN | Top10_LongOnly_Net(25.0bps) | improved | `sharpe_ratio` | — | — | 0.4999 |
| full | backtest_weekly_topN | BuyAndHold_KSE100 | baseline | `sharpe_ratio` | — | — | 1.0156 |
| full | backtest_weekly_topN | RandomTop10_MC500(25.0bps) | baseline | `sharpe_ratio` | — | — | -0.3878 |
| full | backtest_weekly_topN | Top10_LongOnly_Net(25.0bps) | improved | `sharpe_ratio` | — | — | 0.4999 |

## Regression Out-of-Sample R² vs Naive Mean Baseline

| Target | Model | Test RMSE | Test MAE | Out-of-Sample R² |
|---|---|---:|---:|---:|
| Next-5d Return | NaiveMeanBaseline | 0.056737 | 0.038773 | -0.0017 |
| Next-5d Return | Ridge | 0.057084 | 0.039872 | -0.0140 |
| Next-5d Return | HistGradientBoosting | 0.057714 | 0.040174 | -0.0365 |
| Next-5d Return | XGBoostRegressor | 0.057629 | 0.040012 | -0.0335 |
| Next-5d Volatility | NaiveMeanBaseline | 0.238377 | 0.182181 | -0.0000 |
| Next-5d Volatility | Ridge | 0.200152 | 0.151694 | 0.2950 |
| Next-5d Volatility | HistGradientBoosting | 0.195892 | 0.149038 | 0.3247 |
| Next-5d Volatility | XGBoostRegressor | 0.196659 | 0.149763 | 0.3194 |

## Backtest Diagnostics (Information Coefficient & Random Baseline)

- **Test window:** `2025-07-08` to `2026-11-30` (71 weekly rebalances, ~16 months).
- **KSE-100 Buy & Hold (Price-Only):** Total `28.81%`, Ann `19.69%`, Sharpe `1.02`, **Max Drawdown `-20.75%`**.
- **Top-10 Long-Only Gross:** Total `53.19%`, Sharpe `1.22`, Max Drawdown `-30.77%`.
- **Top-10 Long-Only Net (25 bps):** Total `21.01%`, Sharpe `0.50`, Max Drawdown `-32.37%`, Avg Weekly Turnover `66.76%`.
- **Weekly Spearman IC:** mean = `-0.0002`, std = `0.1604`, **t-stat = `-0.01`** (n = 71 weeks).
- **Monte Carlo Random Top-10 (500 trials, same costs):** mean net = `-12.86%` (std `9.21%`), mean Sharpe = `-0.39`. Model sits at **100.0th pct** (net return) and **100.0th pct** (net Sharpe) of random selection (note: unconstrained random churns ~87%/wk).

## Model vs Simple Rule Benchmarks (Same Weekly Rebalance & 25 bps Costs)

| Strategy | Net Return | Sharpe | Max DD | Avg Turnover |
|---|---:|---:|---:|---:|
| **AlphaFlow Top-N Model (Net)** | 21.01% | 0.50 | -32.37% | 66.76% |
| KSE-100 Buy & Hold (Price-Only) | 28.81% | 1.02 | -20.75% | 0.00% |
| Equal-Weight All Liquid Stocks | 18.53% | 0.57 | -26.36% | 1.59% |
| Top-N Trailing 12m Momentum | -6.00% | -0.16 | -32.87% | 12.11% |
| Top-N Lowest 20d Volatility | -2.04% | -0.09 | -27.21% | 31.83% |
| Turnover-Matched Random (500 trials) | -5.73% | -0.18 | — | 63.84% |

- **Turnover-matched random percentile:** Model sits at the **98.8th pct** (net return) and **97.6th pct** (Sharpe) when turnover is matched to the model's.
- **Plain verdict on simple rules:** Weekly IC is ~0 (`t-stat ~ -0.01`), meaning the model shows no statistically significant ranking skill and does not reliably beat simple passive or rule-based benchmarks net of costs.

## Backtest Sensitivity Table (Cost × Rebalance Frequency × Top-N)

| Cost (bps) | Reb (wks) | Top-N | Net Return | Sharpe | Max DD | Turnover |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1 | 5 | 56.70% | 1.11 | -28.37% | 70.99% |
| 0 | 1 | 10 | 53.19% | 1.22 | -30.77% | 66.76% |
| 0 | 1 | 20 | 33.15% | 0.87 | -29.89% | 56.69% |
| 0 | 2 | 5 | 29.57% | 0.57 | -34.72% | 41.13% |
| 0 | 2 | 10 | 36.80% | 0.87 | -32.91% | 38.03% |
| 0 | 2 | 20 | 31.47% | 0.82 | -31.53% | 32.96% |
| 0 | 4 | 5 | 11.08% | 0.25 | -37.05% | 23.94% |
| 0 | 4 | 10 | 30.60% | 0.75 | -31.29% | 22.54% |
| 0 | 4 | 20 | 25.65% | 0.67 | -29.80% | 19.79% |
| 25 | 1 | 5 | 21.89% | 0.45 | -30.43% | 70.99% |
| 25 | 1 | 10 | 21.01% | 0.50 | -32.37% | 66.76% |
| 25 | 1 | 20 | 8.91% | 0.24 | -31.42% | 56.69% |
| 25 | 2 | 5 | 12.09% | 0.24 | -36.07% | 41.13% |
| 25 | 2 | 10 | 19.62% | 0.48 | -34.13% | 38.03% |
| 25 | 2 | 20 | 17.00% | 0.45 | -32.58% | 32.96% |
| 25 | 4 | 5 | 2.00% | 0.05 | -39.09% | 23.94% |
| 25 | 4 | 10 | 20.57% | 0.51 | -32.19% | 22.54% |
| 25 | 4 | 20 | 17.14% | 0.45 | -30.61% | 19.79% |
| 50 | 1 | 5 | -5.28% | -0.11 | -33.64% | 70.99% |
| 50 | 1 | 10 | -4.49% | -0.11 | -33.94% | 66.76% |
| 50 | 1 | 20 | -10.97% | -0.31 | -35.02% | 56.69% |
| 50 | 2 | 5 | -3.09% | -0.06 | -37.40% | 41.13% |
| 50 | 2 | 10 | 4.55% | 0.11 | -35.33% | 38.03% |
| 50 | 2 | 20 | 4.08% | 0.11 | -33.61% | 32.96% |
| 50 | 4 | 5 | -6.37% | -0.15 | -41.07% | 23.94% |
| 50 | 4 | 10 | 11.27% | 0.28 | -33.30% | 22.54% |
| 50 | 4 | 20 | 9.17% | 0.24 | -31.41% | 19.79% |
| 100 | 1 | 5 | -42.97% | -0.97 | -50.62% | 70.99% |
| 100 | 1 | 10 | -40.65% | -1.07 | -47.63% | 66.76% |
| 100 | 1 | 20 | -40.62% | -1.19 | -47.76% | 56.69% |
| 100 | 2 | 5 | -27.69% | -0.58 | -42.40% | 41.13% |
| 100 | 2 | 10 | -20.27% | -0.52 | -37.68% | 38.03% |
| 100 | 2 | 20 | -17.73% | -0.49 | -38.79% | 32.96% |
| 100 | 4 | 5 | -21.22% | -0.49 | -44.86% | 23.94% |
| 100 | 4 | 10 | -5.33% | -0.13 | -36.53% | 22.54% |
| 100 | 4 | 20 | -5.25% | -0.14 | -33.00% | 19.79% |

## Recommender Leakage Verification

- Confirmed: `sector_name` is **NOT** used inside either the `FeatureCosineOnly` baseline (`ann_return`, `ann_volatility`, `sharpe_proxy`, `log_avg_volume`) or the `HybridCorrFeatureSim` similarity matrix (daily return correlation + those 4 features). Therefore `same_sector_precision@5` is a leak-free offline metric.

## Honest Scientific Conclusion

- **Net of realistic transaction costs, the weekly ML ranker does NOT beat passive KSE-100 buy-and-hold** (`+21.01%` net, Sharpe `0.50` vs `+28.81%`, Sharpe `1.02`, Max Drawdown `-20.75%`).
- **Single ~16-month test window:** All test results come from one market regime (`2025-07` to `2026-11`), which is too short to claim durable alpha.
- **Survivorship bias & price-only returns:** Gross returns are inflated by applying today's 100 KSE-100 constituents historically, and cash dividends are omitted.
- **Near-random-walk classification:** The pooled 5-day direction classifier gets test ROC-AUC `~0.51` (near chance), confirming standard market-efficiency behavior. Volatility is far more predictable than price direction.
- **Automated ML testing framework:** **Evidently** (`evidently==0.7.23`) is used as the DeepChecks-equivalent ML testing framework (covering data integrity, train-vs-test feature drift, and performance bounds), as permitted by the CS351 project statement.

## Generated Figures (`docs/figures/`)

- `ts_kse100_forecast.png` — KSE-100 test forecast (Naive vs ARIMA vs XGBoost)
- `classification_comparison.png` — Next-5-day direction (LogReg vs RF vs XGBoost)
- `regression_comparison.png` — Next-5-day return & volatility RMSE comparison
- `clustering_stock_segments.png` — KMeans silhouette & stock risk-return clusters
- `clustering_market_regimes.png` — KSE-100 volatility regime timeline
- `pca_stock_factors.png` — PCA explained variance & 2D sector factor projection
- `association_rules_comparison.png` — Apriori vs FP-Growth runtime & top lift rules
- `backtest_equity_curve.png` — Walk-forward top-N ranker vs KSE-100 buy-and-hold
