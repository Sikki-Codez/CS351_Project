# AlphaFlow — Setup & Runbook

This guide lists the exact commands to set up, test, orchestrate, containerize, and run AlphaFlow from a clean clone (Linux bash or Windows PowerShell).

> **For the Instructor (Dr. Ali Imran Sandhu):** For a 1-command live demo and rubric-by-rubric evaluation checklist, see **[docs/INSTRUCTOR_GUIDE.md](INSTRUCTOR_GUIDE.md)** or simply run `./run_demo.sh` from the repository root.

---

## 1. Environment Setup (Python 3.11+)

```bash
# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

```powershell
# Windows PowerShell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

## 2. Stage 1 — Data Ingestion & Sample Generation

```bash
# Full ingestion (historical CSV + live PSX API, cached to data/cache/)
python -m src.ingestion.pipeline --workers 4

# Offline re-run from disk cache only
python -m src.ingestion.pipeline --offline

# Regenerate frozen data/sample/ (10 stocks + index, ~3 years)
python -m src.ingestion.make_samples
```

---

## 3. Stage 2 — Training All 7 ML Tasks & Backtest

```bash
# Fast offline training on frozen data/sample/ (recommended for instant demo & CI)
python -m src.models.train_all --mode sample

# Full training + figure generation on full processed data
python -m src.models.train_all --mode full
```

---

## 4. Stage 3 — FastAPI Serving & Live-Demo Frontend

```bash
# Start FastAPI + Interactive Live-Demo Dashboard
uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --reload
```

- **Live-Demo Dashboard:** `http://127.0.0.1:8000/`
- **Interactive Swagger UI:** `http://127.0.0.1:8000/docs`
- **Health Check:** `http://127.0.0.1:8000/health`

---

## 5. Stage 4 — Prefect Workflow Orchestration

```bash
# Run the full 6-task orchestrated pipeline once (offline sample mode)
python -m flows.alphaflow_pipeline --mode sample

# Run in full mode with live PSX ingestion + optional Discord notifications
# (Set DISCORD_WEBHOOK_URL in .env to enable Discord alerts)
python -m flows.alphaflow_pipeline --mode full --live

# Serve recurring weekday deployment (Mon-Fri 17:30 PKT / 12:30 UTC)
python -m flows.alphaflow_pipeline --mode full --live --serve
```

---

## 6. Stage 5 — Docker & Docker Compose

```bash
# Build & run standalone FastAPI + Dashboard container
docker build -t alphaflow:latest .
docker run -d --name alphaflow-api -p 8000:8000 alphaflow:latest

# Verify container health
curl http://127.0.0.1:8000/health

# Optional Bonus: Full MLOps stack (FastAPI + Prefect Server + Postgres)
docker compose up --build -d
# FastAPI Dashboard: http://127.0.0.1:8000/
# Prefect UI:        http://127.0.0.1:4200/
```

---

## 7. Linting & Offline Unit + API + Prefect + Evidently ML Tests

```bash
ruff check src tests flows
pytest -v
```
