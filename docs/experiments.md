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
| full | regression_return_5d | Ridge | baseline | `rmse` | 0.0596 | 0.0666 | 0.0571 |
| full | regression_return_5d | HistGradientBoosting | improved | `rmse` | 0.0556 | 0.0673 | 0.0577 |
| full | regression_return_5d | XGBoostRegressor | improved | `rmse` | 0.0570 | 0.0670 | 0.0576 |
| full | regression_volatility_5d | Ridge | baseline | `rmse` | 0.1848 | 0.2309 | 0.2002 |
| full | regression_volatility_5d | HistGradientBoosting | improved | `rmse` | 0.1772 | 0.2281 | 0.1959 |
| full | regression_volatility_5d | XGBoostRegressor | improved | `rmse` | 0.1796 | 0.2283 | 0.1967 |
| full | clustering_stocks | KMeans(k=2) | baseline | `silhouette` | — | — | 0.2712 |
| full | clustering_stocks | KMeans(k=3) | improved | `silhouette` | — | — | 0.2759 |
| full | clustering_market_regimes | KMeans(k=3) | baseline | `silhouette` | — | — | 0.4178 |
| full | clustering_market_regimes | GaussianMixture(k=3) | improved | `silhouette` | — | — | 0.4893 |
| full | pca_return_factors | PCA(n=2) | baseline | `explained_variance` | — | — | 0.3626 |
| full | pca_return_factors | PCA(n=10) | improved | `explained_variance` | — | — | 0.5050 |
| full | association_rules | Apriori | baseline | `runtime_ms` | — | — | 8.6630 |
| full | association_rules | FP-Growth | improved | `runtime_ms` | — | — | 21.8391 |
| full | recommendation_content_based | FeatureCosineOnly | baseline | `same_sector_precision@5` | — | — | 0.0909 |
| full | recommendation_content_based | HybridCorrFeatureSim | improved | `same_sector_precision@5` | — | — | 0.2078 |
| full | backtest_weekly_topN | BuyAndHold_KSE100 | baseline | `sharpe_ratio` | — | — | 1.0156 |
| full | backtest_weekly_topN | Top10_LongOnly_Net(25.0bps) | improved | `sharpe_ratio` | — | — | 0.4999 |

## Generated Figures (`docs/figures/`)

- `ts_kse100_forecast.png` — KSE-100 index test-period forecast (Naive vs ARIMA vs XGBoost)
- `classification_comparison.png` — Next-5-day direction metrics (LogReg vs RandomForest vs XGBoost)
- `regression_comparison.png` — Next-5-day return & volatility RMSE comparison
- `clustering_stock_segments.png` — KMeans elbow/silhouette & stock risk-return clusters
- `clustering_market_regimes.png` — KSE-100 volatility regime timeline
- `pca_stock_factors.png` — PCA explained variance & 2D sector factor projection
- `association_rules_comparison.png` — Apriori vs FP-Growth runtime & top lift rules
- `backtest_equity_curve.png` — Walk-forward top-N ranker vs KSE-100 buy-and-hold
