# AlphaFlow — ML Experiments & Baseline vs Improved Comparison

Generated automatically from [`experiments/results.csv`](../experiments/results.csv). All seven ML tasks in **AlphaFlow — Financial Intelligence Platform (Economics & Finance)** are evaluated with reproducible splits (`RANDOM_SEED=42`) and **zero test-set hyperparameter tuning**.

## 1. Classification — Bank Customer Churn (`Exited`)

| Model | Role | Accuracy | Precision | Recall | F1 | ROC-AUC (Test) | ROC-AUC (Train) | Time (s) | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| LogisticRegression | baseline | 0.7115 | 0.3887 | 0.7230 | 0.5056 | 0.7798 | 0.7689 | 0.41 | Leakage-free baseline with balanced class weights |
| RandomForest | improved | 0.8145 | 0.5336 | 0.7206 | 0.6131 | 0.8649 | 0.9186 | 6.55 | Engineered features + regularized RF with balanced weights |
| XGBoost | improved | 0.8075 | 0.5187 | 0.7819 | 0.6237 | 0.8746 | 0.9137 | 3.37 | Engineered features + regularized XGBoost with scale_pos_weight |
| KerasANN | improved_neural | 0.7760 | 0.4704 | 0.7794 | 0.5867 | 0.8631 | 0.8671 | 88.31 | tensorflow-cpu MLP (32-16-1, epochs=25, class_weight) |
| LogisticRegression (+Complain LEAK) | ablation_leakage | 0.9985 | 0.9975 | 0.9951 | 0.9963 | 0.9983 | 0.9997 | 0.20 | Target leakage ablation (Complain=99.86% agreement; NOT deployed) |
| XGBoost (+Complain LEAK) | ablation_leakage | 0.9985 | 0.9975 | 0.9951 | 0.9963 | 0.9968 | 0.9999 | 0.57 | Target leakage ablation (Complain=99.86% agreement; NOT deployed) |

![Churn Model Comparison](figures/churn_model_comparison.png)

## 2. Regression — Bank Customer Account `Balance`

| Model | Role | RMSE | MAE | R² (Test) | R² (Train) | Time (s) | Notes |
|---|---|---:|---:|---:|---:|---:|---|
| LinearRegression | baseline | 53838.78 | 46562.25 | 0.2488 | 0.2555 | 0.10 | Linear baseline on raw bank attributes |
| GradientBoosting | improved | 51212.90 | 41659.21 | 0.3203 | 0.3497 | 5.20 | Engineered features + regularized GradientBoostingRegressor |
| XGBRegressor | improved | 51198.92 | 41646.55 | 0.3207 | 0.3532 | 0.37 | Engineered features + regularized XGBRegressor |

![Balance Regression Comparison](figures/balance_regression.png)

## 3a. Clustering — Bank Customer Segmentation (KMeans)

| Model | Role | k | Silhouette Score | Inertia | Time (s) | Notes |
|---|---|---:|---:|---:|---:|---|
| KMeans_Unscaled_k4 | baseline | 4 | 0.5110 | 13690548041862.1 | 2.64 | Unscaled baseline dominated by Balance/EstimatedSalary scale |
| KMeans_Scaled_k8 | improved | 8 | 0.1511 | 47985.6 | 12.80 | Standardized features; best k=8 selected via silhouette sweep k=2..8 |

![Bank KMeans Elbow & Silhouette](figures/bank_kmeans_selection.png)

## 3b. Clustering — Online Retail RFM Segmentation

| Model | Role | k | Silhouette Score | Inertia | Time (s) | Notes |
|---|---|---:|---:|---:|---:|---|
| RFM_Raw_KMeans_k3 | baseline | 3 | 0.7057 | 138098378.4 | 0.54 | Raw unscaled RFM on Germany (94 customers) |
| RFM_LogScaled_KMeans_k3 | improved | 3 | 0.3598 | 100.5 | 6.01 | log1p + StandardScaler RFM on Germany (94 customers) |

![Retail RFM Segments](figures/retail_rfm_segments.png)

## 4. Dimensionality Reduction — Bank Numeric Features (PCA)

| Model | Role | Components | Cumulative Explained Variance | Time (s) | Notes |
|---|---|---:|---:|---:|---|
| PCA_2D | baseline | 2 | 0.3015 | 0.04 | 2-component projection for 2D visual inspection |
| PCA_Var90 | improved | 7 | 0.9133 | 0.06 | Retains >= 90% variance (7/8 dims) |

![PCA Explained Variance & 2D Projection](figures/bank_pca_analysis.png)

## 5. Association Rules — Online Retail Baskets (Germany)

| Algorithm | Role | Rules Found | Avg Lift | Max Lift | Avg Confidence | Time (s) | Notes |
|---|---|---:|---:|---:|---:|---:|---|
| Apriori | baseline | 34 | 5.385 | 18.074 | 0.688 | 0.0190 | Germany baskets (404 invoices), min_support=0.04, min_conf=0.5 |
| FP-Growth | improved | 34 | 5.385 | 18.074 | 0.688 | 0.0530 | Germany baskets (404 invoices), identical thresholds (min_support=0.04); exact same rules as Apriori (0.37x runtime ratio) |

![Association Rules Support vs Lift](figures/association_rules.png)

## 6. Recommendation System — Item-Based Collaborative Filtering

| Model | Role | Precision@5 | Recall@5 | Hit Rate@5 | Hit Rate@10 | Evaluated Users | Time (s) | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---|
| PopularityBaseline | baseline | 0.0265 | 0.0133 | 0.1188 | 0.1966 | 2736 | 0.57 | Top-N popular unseen items (All Countries, top 500 items) |
| ItemBasedCF_Cosine | improved | 0.0575 | 0.0282 | 0.2069 | 0.2979 | 2736 | 1.15 | Item-item cosine similarity on log1p quantities (All Countries, 2736 holdout users) |

## 7. Time Series Forecasting — KSE-100 Daily Index (Chronological Split)

| Model | Role | RMSE | MAE | MAPE (%) | Directional Acc | Time (s) | Notes |
|---|---|---:|---:|---:|---:|---:|---|
| NaivePersistence | baseline | 583.48 | 272.50 | 0.849 | 0.0000 | 0.00 | Random-walk benchmark: next Close = today Close |
| ARIMA(1,1,1) | baseline | 583.10 | 273.54 | 0.851 | 0.5152 | 0.30 | Classical univariate ARIMA(1,1,1) fitted strictly on train split |
| XGBoost_LagRolling | improved | 583.04 | 275.21 | 0.852 | 0.5470 | 1.47 | TimeSeriesSplit CV on train (val_RMSE=176.48, depth=3, reg_lambda=25.0); evaluated once on held-out test split |

![KSE-100 Forecast Comparison](figures/kse100_forecast.png)

## Key Observations

1. **Best-Performing Models:**
   - **Churn Classification (Leakage-Free):** Non-linear tree ensembles (RandomForest / XGBoost) and the Keras ANN substantially outperform the Logistic Regression baseline on ROC-AUC and F1 because churn depends strongly on non-linear interactions (`Age`, `NumOfProducts`, `IsActiveMember`, and `Geography`).
   - **Target Leakage Ablation (`Complain`):** Including `Complain` inflates ROC-AUC/Accuracy to ~0.998+ due to 99.86% post-hoc agreement with `Exited`. We explicitly exclude `Complain` from production models and log both runs above.
   - **Balance Regression (Leakage-Free Verified):** Gradient Boosting / XGBoost outperform Linear Regression because 36.17% of accounts have an exact zero balance, creating a sharp non-linear boundary tied to `Geography` and `NumOfProducts`. Verified programmatically that zero `Balance`-derived features (`IsZeroBalance`, `BalanceSalaryRatio`) enter the balance model.
   - **Association Rules (Identical Thresholds):** Apriori and FP-Growth are run with identical `min_support=0.04`, `min_confidence=0.5`, `min_lift=1.2`, and `max_len=3`, yielding the exact same rule set while comparing runtime.
   - **Recommendation (Large Holdout):** Evaluated on all repeat customers (2+ invoices) via chronological leave-last-invoice-out across the top-500 product catalog (raw mode evaluates thousands of users; sample mode evaluates Germany only and is flagged for small-sample statistical noise).
   - **KSE-100 Forecasting (Train-Only CV):** XGBoost hyperparameters are selected exclusively via `TimeSeriesSplit` inside the 80% chronological training window and evaluated once on the held-out 20% test window. Daily stock indices behave near a random walk, so RMSE gains over Naive/ARIMA are modest while directional accuracy provides a small positive edge.
2. **Validation Hygiene (Zero Test-Set Tuning):**
   - No hyperparameters are tuned on test splits anywhere: Churn ANN early stopping uses an internal validation slice of `x_train`; KSE-100 uses `TimeSeriesSplit` strictly on `train_df`; Balance and Churn tree models use fixed regularized settings.
3. **Overfitting vs Underfitting Signs:**
   - Linear baselines (Logistic Regression, Linear Regression) exhibit mild underfitting on non-linear tabular patterns (similar, lower train & test scores).
   - Deeper tree ensembles show a noticeable train-vs-test gap (mild overfitting) that is controlled using constrained `max_depth`, `min_samples_leaf`, and regularization (`reg_lambda`, `subsample`).
   - The Keras ANN uses `Dropout` and `EarlyStopping` to prevent memorization.
4. **Data Quality Issues Impacting Models:**
   - **Bank Churn:** Target leakage in `Complain` (dropped), class imbalance (20.4% churn, handled with balanced class weights), and zero-inflated `Balance`.
   - **Online Retail:** 24.9% missing `CustomerID`, 9,288 cancelled `C*` invoices, and non-product fee codes (`POSTAGE`, `DOT`) filtered before basket & CF modeling.
   - **KSE-100:** Concatenated raw CSV with 3,221 shifted PSX rows (realigned), a 366-day calendar gap (`2021-02-23` → `2022-02-24`) with a level jump, and 100% missing `Volume` throughout 2022–2023 (excluded from predictive features).
