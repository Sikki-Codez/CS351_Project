# AlphaFlow — Financial Intelligence Platform (End-to-End ML & MLOps Pipeline)

**Course:** CS351 Artificial Intelligence — Ghulam Ishaq Khan Institute of Engineering Sciences and Technology (GIKI)  
**Domain:** Economics & Finance  
**Team:** 2 Students  

An end-to-end Machine Learning & MLOps platform in the **Economics & Finance** domain that integrates seven ML tasks into one production-style pipeline served via FastAPI, orchestrated with Prefect, validated with automated unit & ML tests, containerized with Docker, and automated via GitHub Actions CI/CD.

## Business Problem & ML Tasks

| Task | Dataset | Models (Baseline vs Improved) | Primary Metrics |
|------|---------|-------------------------------|-----------------|
| **Classification** | Bank Customer Churn | Logistic Regression vs RandomForest / XGBoost + Keras ANN (`tensorflow-cpu`) | Accuracy, Precision, Recall, F1, ROC-AUC |
| **Regression** | Bank Customer Churn (`Balance`) | Linear Regression vs Gradient Boosting | RMSE, MAE, R² |
| **Clustering** | Bank Churn + Online Retail | KMeans (Elbow + Silhouette) & Retail RFM Segmentation | Silhouette Score, Inertia |
| **Dimensionality Reduction** | Bank Customer Churn | PCA on numeric features | Explained Variance Ratio |
| **Association Rules** | Online Retail | FP-Growth / Apriori (`mlxtend`) | Support, Confidence, Lift |
| **Recommendation** | Online Retail | Item-Based Collaborative Filtering (Cosine Similarity) | Holdout Precision@K, Hit Rate@K |
| **Time Series Forecasting** | KSE-100 Daily Index | Naive + ARIMA vs XGBoost (Lag & Rolling Features) | RMSE, MAE, MAPE |

## Repository Structure

```text
├── .github/workflows/       # GitHub Actions CI, training trigger, and CD workflows
├── data/
│   ├── raw/                 # Full raw datasets (Online_Retail.csv gitignored; see data/README.md)
│   ├── sample/              # Reproducible lightweight subsets used by tests & CI
│   └── README.md            # Dataset provenance & download instructions
├── docs/                    # Project statement PDF, checklist, diagrams, experiments & report docs
├── experiments/             # Logged experiment results (results.csv)
├── flows/                   # Prefect orchestration pipeline (training_flow.py)
├── models/                  # Versioned model artifacts (gitignored)
├── notebooks/               # Exploratory Data Analysis (EDA) notebooks
├── src/
│   ├── config.py            # Environment & relative path configuration
│   ├── ingestion/           # Data loading, cleaning, and sample generation
│   ├── features/            # Feature engineering pipelines
│   ├── models/              # Train/predict modules for all 7 ML tasks
│   ├── evaluation/          # Metrics logging & DeepChecks/Evidently ML checks
│   └── api/                 # FastAPI serving layer & Pydantic schemas
├── tests/                   # Pytest unit, API, and ML validation suites
├── .env.example             # Environment variable template (never commit .env)
├── pyproject.toml           # Ruff linter & pytest configuration
└── requirements.txt         # Pinned Python 3.11 dependencies
```

## Quick Start (Python 3.11)

### Windows (PowerShell)
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
python -m src.ingestion.make_samples
```

### Linux / macOS
```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
python -m src.ingestion.make_samples
```

## Documentation
- [Requirements Checklist](docs/REQUIREMENTS_CHECKLIST.md)
- [Dataset Guide](data/README.md)
- [Official Project Statement PDF](docs/CS351_Project_Statement_ML_Engineering%20(1).pdf)
