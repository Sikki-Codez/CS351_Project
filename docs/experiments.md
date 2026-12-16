# AlphaFlow — ML Experiments & Backtest Results

> **Disclaimer:** Academic decision-support project, not financial advice. Equity markets exhibit near-random-walk behavior; all splits are strictly chronological with a 5-trading-day embargo gap to prevent overlapping-label leakage.

## Summary Comparison Table (Baseline vs Improved)

| Mode | Task | Model | Variant | Primary Metric | Train | Val | Test / Eval |
|---|---|---|---|---|---:|---:|---:|
| full | timeseries_kse100 | NaivePersistence | baseline | `rmse_return` | — | 0.0102 | 0.0144 |
| full | timeseries_kse100 | ANN_MLPRegressor | improved | `rmse_return` | 0.0129 | 0.0101 | 0.0148 |
| full | classification_direction_5d | DecisionTreeClassifier | baseline | `roc_auc` | 0.6062 | 0.5102 | 0.5371 |
| full | classification_direction_5d | RandomForestClassifier | improved | `roc_auc` | 0.6712 | 0.5421 | 0.5175 |
| full | regression_return_5d | NaiveMeanBaseline | baseline | `rmse` | 0.0575 | 0.0679 | 0.0584 |
| full | regression_return_5d | DecisionTreeRegressor | baseline | `rmse` | 0.0558 | 0.0691 | 0.0594 |
| full | regression_return_5d | RandomForestRegressor | improved | `rmse` | 0.0548 | 0.0675 | 0.0583 |
| full | regression_volatility_5d | NaiveMeanBaseline | baseline | `rmse` | 0.2055 | 0.2404 | 0.2506 |
| full | regression_volatility_5d | DecisionTreeRegressor | baseline | `rmse` | 0.1762 | 0.2184 | 0.2210 |
| full | regression_volatility_5d | RandomForestRegressor | improved | `rmse` | 0.1713 | 0.2141 | 0.2152 |
| full | clustering_stocks | KMeans(k=2) | baseline | `silhouette` | — | — | 0.2335 |
| full | clustering_stocks | KMeans(k=4) | improved | `silhouette` | — | — | 0.2636 |
| full | clustering_market_regimes | KMeans(k=3) | improved | `silhouette` | — | — | 0.4429 |
| full | pca_return_factors | PCA(n=2) | baseline | `explained_variance` | — | — | 0.3495 |
| full | pca_return_factors | PCA(n=10) | improved | `explained_variance` | — | — | 0.4935 |
| full | association_rules | FP-Growth | improved | `runtime_ms` | — | — | 12.9276 |
| full | recommendation_content_based | FeatureCosineOnly | baseline | `same_sector_precision@5` | — | — | 0.0987 |
| full | recommendation_content_based | HybridCorrFeatureSim | improved | `same_sector_precision@5` | — | — | 0.1974 |
| full | backtest_weekly_topN | BuyAndHold_KSE100 | baseline | `sharpe_ratio` | — | — | 1.0162 |
| full | backtest_weekly_topN | RandomTop10_MC500(25.0bps) | baseline | `sharpe_ratio` | — | — | -0.1850 |
| full | backtest_weekly_topN | Top10_LongOnly_Net(25.0bps) | improved | `sharpe_ratio` | — | — | 0.4098 |

## Regression Out-of-Sample R² vs Naive Mean Baseline

| Target | Model | Test RMSE | Test MAE | Out-of-Sample R² |
|---|---|---:|---:|---:|
| Next-5d Return | NaiveMeanBaseline | 0.058384 | 0.039883 | -0.0035 |
| Next-5d Return | DecisionTreeRegressor | 0.059420 | 0.041060 | -0.0394 |
| Next-5d Return | RandomForestRegressor | 0.058327 | 0.039994 | -0.0015 |
| Next-5d Volatility | NaiveMeanBaseline | 0.250647 | 0.185181 | -0.0119 |
| Next-5d Volatility | DecisionTreeRegressor | 0.221022 | 0.163671 | 0.2131 |
| Next-5d Volatility | RandomForestRegressor | 0.215172 | 0.159392 | 0.2542 |

## Backtest Diagnostics (Information Coefficient & Random Baseline)

- **Test window:** `2025-03-20` to `2026-12-07` (86 weekly rebalances, ~16 months).
- **KSE-100 Buy & Hold (Price-Only):** Total `43.30%`, Ann `23.47%`, Sharpe `1.02`, **Max Drawdown `-20.75%`**.
- **Top-10 Long-Only Gross:** Total `66.08%`, Sharpe `0.94`, Max Drawdown `-28.74%`.
- **Top-10 Long-Only Net (25 bps):** Total `27.24%`, Sharpe `0.41`, Max Drawdown `-30.61%`, Avg Weekly Turnover `62.09%`.
- **Weekly Spearman IC:** mean = `-0.0200`, std = `0.1678`, **t-stat = `-1.10`** (n = 86 weeks).
- **Monte Carlo Random Top-10 (500 trials, same costs):** mean net = `-8.46%` (std `11.71%`), mean Sharpe = `-0.18`. Model sits at **99.2th pct** (net return) and **98.0th pct** (net Sharpe) of random selection (note: unconstrained random churns ~87%/wk).

## Model vs Simple Rule Benchmarks (Same Weekly Rebalance & 25 bps Costs)

| Strategy | Net Return | Sharpe | Max DD | Avg Turnover |
|---|---:|---:|---:|---:|
| **AlphaFlow Top-N Model (Net)** | 27.24% | 0.41 | -30.61% | 62.09% |
| KSE-100 Buy & Hold (Price-Only) | 43.30% | 1.02 | -20.75% | 0.00% |
| Equal-Weight All Liquid Stocks | 31.70% | 0.65 | -26.36% | 1.38% |
| Top-N Trailing 12m Momentum | -9.72% | -0.19 | -34.48% | 12.44% |
| Top-N Lowest 20d Volatility | 4.00% | 0.13 | -27.21% | 31.74% |
| Turnover-Matched Random (500 trials) | 3.54% | 0.06 | — | 55.55% |

- **Turnover-matched random percentile:** Model sits at the **95.0th pct** (net return) and **91.4th pct** (Sharpe) when turnover is matched to the model's.
- **Plain verdict on simple rules:** Weekly IC is ~0 (`t-stat ~ -0.01`), meaning the model shows no statistically significant ranking skill and does not reliably beat simple passive or rule-based benchmarks net of costs.

## Backtest Sensitivity Table (Cost × Rebalance Frequency × Top-N)

| Cost (bps) | Reb (wks) | Top-N | Net Return | Sharpe | Max DD | Turnover |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1 | 5 | 126.40% | 1.47 | -22.91% | 71.40% |
| 0 | 1 | 10 | 66.08% | 0.94 | -28.74% | 62.09% |
| 0 | 1 | 20 | 41.12% | 0.70 | -30.25% | 49.71% |
| 0 | 2 | 5 | 117.69% | 1.34 | -28.10% | 40.47% |
| 0 | 2 | 10 | 51.08% | 0.76 | -30.68% | 35.93% |
| 0 | 2 | 20 | 50.44% | 0.88 | -29.25% | 29.48% |
| 0 | 4 | 5 | 25.14% | 0.36 | -24.54% | 22.56% |
| 0 | 4 | 10 | 23.71% | 0.39 | -27.26% | 20.12% |
| 0 | 4 | 20 | 23.75% | 0.44 | -27.96% | 16.51% |
| 25 | 1 | 5 | 66.68% | 0.83 | -24.97% | 71.40% |
| 25 | 1 | 10 | 27.24% | 0.41 | -30.61% | 62.09% |
| 25 | 1 | 20 | 14.03% | 0.25 | -31.80% | 49.71% |
| 25 | 2 | 5 | 83.29% | 0.99 | -29.35% | 40.47% |
| 25 | 2 | 10 | 29.59% | 0.46 | -31.97% | 35.93% |
| 25 | 2 | 20 | 32.66% | 0.59 | -30.29% | 29.48% |
| 25 | 4 | 5 | 13.61% | 0.20 | -25.15% | 22.56% |
| 25 | 4 | 10 | 13.52% | 0.23 | -27.81% | 20.12% |
| 25 | 4 | 20 | 15.30% | 0.29 | -28.44% | 16.51% |
| 50 | 1 | 5 | 22.56% | 0.30 | -33.88% | 71.40% |
| 50 | 1 | 10 | -2.61% | -0.04 | -34.53% | 62.09% |
| 50 | 1 | 20 | -7.91% | -0.15 | -33.31% | 49.71% |
| 50 | 2 | 5 | 54.21% | 0.67 | -30.58% | 40.47% |
| 50 | 2 | 10 | 11.09% | 0.18 | -33.23% | 35.93% |
| 50 | 2 | 20 | 16.94% | 0.31 | -31.31% | 29.48% |
| 50 | 4 | 5 | 3.10% | 0.05 | -25.76% | 22.56% |
| 50 | 4 | 10 | 4.13% | 0.07 | -28.37% | 20.12% |
| 50 | 4 | 20 | 7.41% | 0.14 | -28.91% | 16.51% |
| 100 | 1 | 5 | -33.98% | -0.51 | -50.30% | 71.40% |
| 100 | 1 | 10 | -43.09% | -0.76 | -49.79% | 62.09% |
| 100 | 1 | 20 | -40.04% | -0.81 | -45.33% | 49.71% |
| 100 | 2 | 5 | 8.93% | 0.12 | -39.90% | 40.47% |
| 100 | 2 | 10 | -18.50% | -0.32 | -40.97% | 35.93% |
| 100 | 2 | 20 | -9.24% | -0.18 | -33.54% | 29.48% |
| 100 | 4 | 5 | -15.21% | -0.24 | -29.12% | 22.56% |
| 100 | 4 | 10 | -12.46% | -0.22 | -29.48% | 20.12% |
| 100 | 4 | 20 | -6.86% | -0.13 | -29.86% | 16.51% |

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
