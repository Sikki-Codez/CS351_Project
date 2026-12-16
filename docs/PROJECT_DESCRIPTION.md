# AlphaFlow — Plain-Language Project Description

## What AlphaFlow is

AlphaFlow is a university software and artificial intelligence project built for Pakistan's main stock market, the Pakistan Stock Exchange (specifically its top 100 companies, called the KSE-100). Its job is to collect daily stock prices, clean up messy records, train seven different families of machine learning models to study market behavior, and serve those insights through a live web service (API) backed by automated quality checks. Right now, AlphaFlow has completed its data foundation, its full machine learning and backtesting engine, and its FastAPI web service with automated data-integrity, drift, and model-performance tests. In upcoming stages, we will automate daily updates with Prefect, package the system in Docker, and connect GitHub Actions for continuous delivery.

## How it works, step by step

1. **Gather old and new market prices:** AlphaFlow reads a saved historical file of the KSE-100 index (going back to 2008) and fetches up-to-date daily closing prices from the Pakistan Stock Exchange for the index and its 100 member companies.
2. **Clean and check the numbers:** It fixes mismatched columns, sorts dates in order, removes impossible prices (like zero or negative numbers), repairs mismatched daily highs and lows, filters out thinly traded stocks, and flags sudden price jumps caused by stock splits or bonus shares so they do not confuse the models.
3. **Create strictly past-only clues (features):** For each trading day, it summarizes recent price trends, volatility (how jumpy a stock is), trading volume, and overall market mood using *only* information already known on or before that day.
4. **Train and compare seven AI models:** It tests simple baseline methods against stronger machine learning models across forecasting, up/down direction, return and risk estimation, stock grouping, factor compression, market event rules, and similar-stock recommendations—leaving a 5-trading-day buffer gap between training, tuning, and testing periods so no future information leaks backward.
5. **Run an honest simulated portfolio test (backtest):** Every week during the unseen test period, it picks the top 10 predicted stocks, subtracts realistic trading fees, and compares the result against both random stock picking and simply buying and holding the KSE-100 index.
6. **Serve answers through a web service (FastAPI) with automated checks:** Any user or app can ask AlphaFlow for predictions, forecasts, stock groups, similar stocks, market rules, or backtest results over standard web requests, while automated tests check data health, data drift, and model sanity before any update is allowed to go live.
7. *(Coming in later stages)* Run automated daily updates with Prefect, package everything in Docker, and automate deployment with GitHub Actions.

---

## Stage 1: Building a clean foundation and gathering PSX market data

**What we added:**  
We set up a fresh, well-organized project workspace and archived an older project safely on a separate backup branch. We built a polite data collector that downloads daily prices for all 100 companies in the KSE-100 index and combines them with a historical KSE-100 file going back to February 2008—giving us 4,656 trading days for the index and 227,593 daily stock records across all 100 companies with zero failed downloads. While checking the old file, we caught a hidden formatting mix-up where older rows had shifted columns and a missing year in 2021–2022, and our cleaner fixed both automatically by blending in official exchange records. We also built an automated checker that caught and fixed 737 mismatched daily high/low prices, removed 822 invalid zero/negative price rows, and saved a small 10-stock offline sample plus an exploratory notebook and automated tests.

**Why it matters:**  
Machine learning models are only as trustworthy as the data fed into them—if broken prices or shifted columns slip in, every prediction later will be misleading. Caching data locally and keeping a small offline sample also means we can test our work reliably in seconds without bothering the stock exchange's servers.

**In one line:**  
AlphaFlow now collects, cleans, verifies, and stores nearly 19 years of KSE-100 index data and 10 years of daily prices for all 100 constituent stocks.

---

## Stage 2: Teaching AlphaFlow seven AI skills and testing them honestly

**What we added:**  
First, we investigated the 26 unusually large single-day price jumps from Stage 1 and confirmed that 23 of them were real corporate events like 5-for-1 or 2-for-1 stock splits (for example in Lucky Cement, Systems Ltd, and UBL), so we automatically exclude days around those splits from confusing our models. We also added a liquidity filter so only actively traded companies (77 out of 100 KSE-100 stocks) enter the models and trading test. Then we built and compared simple baselines against stronger models across all seven required AI tasks: next-day index forecasting, next-week up/down direction (where the honest test score was right around 51 out of 100, basically a coin flip), next-week return and risk estimation (compared against a simple training-average baseline, showing that volatility is much more predictable than price direction), stock grouping and market stress detection, principal-component factor analysis (where 10 factors capture about half of all daily stock movements), market event association rules (using FP-Growth to uncover recurring sector and index co-movement patterns), and a content-based similar-stock recommender that more than doubled our baseline's sector accuracy without ever peeking at sector names. Finally, our weekly simulated trading test across one ~16-month test window (`July 2025` to `November 2026`) gave an honest reality check: although our ranker beat 500 random weekly-traded portfolios (which lost about 13% on average after fees), its net return after a 0.25% trading fee was about 21%—**below** simply buying and holding the KSE-100 index (about 29%, with a smaller worst drop of -21% vs -32%)—and its weekly ranking correlation with actual returns was essentially zero (`-0.0002`).

**Why it matters:**  
Stock markets are notoriously hard to beat, and sloppy machine learning often looks amazing on paper only because it accidentally peeks into the future, ignores survivorship bias, or forgets trading fees. Reporting these honest numbers—including when a model does *not* beat passive buy-and-hold—is what separates trustworthy engineering from hype.

**In one line:**  
AlphaFlow now trains, versions, and compares all seven AI model families and runs an honest weekly trading simulation with fees, random baselines, and sensitivity checks.

---

## Stage 3: Turning AlphaFlow into a web service with automated quality checks

**What we added:**  
We built a FastAPI web service with 12 clear endpoints so another program or browser can ask AlphaFlow for a system health check, data status, next-week up/down direction (for a single stock, custom numbers, or an uploaded CSV file), next-week return and volatility estimates, multi-day price forecasts, stock risk groups, similar stocks, risk-profile recommendations, market event rules, top daily signals, and the full backtest summary. Every response carries a clear "not financial advice" disclaimer, and if trained model files are missing on startup, the service returns a polite "service unavailable" (HTTP 503) message instead of crashing. We also built two offline test suites—one that tests every web endpoint on our small frozen sample, and an automated ML quality gate powered by **Evidently** (used as the DeepChecks-equivalent ML testing framework permitted by the course brief) that checks data integrity, measures how much newer market data has drifted from older training data, and verifies that model metrics stay within sane bounds so bad updates get blocked automatically.

**Why it matters:**  
Models sitting inside notebooks cannot help anyone; wrapping them in a tested, well-structured web service makes AlphaFlow usable like a real software product, and automated ML checks act like a safety inspector that stops broken data or collapsed models from ever reaching users.

**In one line:**  
AlphaFlow now serves all seven AI tasks through a 12+ endpoint FastAPI web service and an offline-capable live-demo dashboard guarded by automated API and Evidently ML quality tests.

---

## Stage 4–6: Orchestration, Containerization, CI/CD & Final Report

**What we added:**  
We connected the entire pipeline with **Prefect** (`flows/alphaflow_pipeline.py`) so live PSX ingestion (powered by our integrated `psx-data-reader` in `src/ingestion/psx_reader.py`), validation, feature engineering, training, Evidently quality gating, and model version promotion run in sequence with automatic retries and optional Discord webhook alerts. We built a **beginner-friendly, zero-jargon web dashboard** served directly from FastAPI (`GET /`, zero external CDNs so it works even offline), packaged the system in a multi-stage slim **Dockerfile** plus an optional **Docker Compose** stack (FastAPI + Prefect Server + PostgreSQL), and added **GitHub Actions CI/CD** workflows (`.github/workflows/ci.yml`, `train.yml`, `cd.yml`) that block deployment if linting, unit tests, or Evidently ML checks fail. Finally, we completed the full project report (`docs/PROJECT_REPORT.md`) with Mermaid diagrams and observations (`docs/OBSERVATIONS.md`).

**In one line:**  
AlphaFlow is now a complete, containerized, CI/CD-gated, Prefect-orchestrated MLOps system ready for live demonstration.

---

## Words explained

- **KSE-100:** A scoreboard tracking the 100 largest and most active companies listed on the Pakistan Stock Exchange.
- **OHLCV:** Five basic daily numbers for a stock: **O**pen (starting price), **H**igh (highest price of the day), **L**ow (lowest price), **C**lose (ending price), and **V**olume (how many shares were traded).
- **API (Application Programming Interface):** A structured doorway that lets one computer program politely ask another service (like the stock exchange or AlphaFlow's own web server) for data or predictions.
- **Endpoint:** One specific web address inside an API—for example `/health` to check if the server is awake, or `/forecast/KSE100` to ask for an index forecast.
- **FastAPI:** A modern Python framework used to build fast, self-documenting web APIs that automatically check whether incoming requests have valid numbers and formats.
- **Cache:** A local pantry where downloaded data is saved temporarily, so the program does not have to fetch the exact same information from the internet over and over.
- **Pipeline:** An assembly line of small steps—such as downloading, cleaning, checking, and saving—that runs in a fixed order from start to finish.
- **Unit test:** A small automated check that makes sure one specific piece of code still works properly every time we make a change.
- **Model:** A computer program that learns patterns from past examples so it can make educated guesses on new data.
- **Baseline:** A very simple starting method (like guessing tomorrow's price will be the same as today's) used as a yardstick to see whether a fancier AI model actually helps.
- **Overfitting:** When a model memorizes past quirks instead of learning real patterns—like a student who memorizes old exam answers word-for-word and then struggles on a new test.
- **Embargo gap:** A small waiting buffer (here, 5 trading days) left between the study period and the test period so overlapping multi-day answers never accidentally leak from the future into training.
- **Backtest:** A historical "what-if" replay that tests how a trading idea would have performed on past unseen data after subtracting trading fees.
- **Survivorship bias:** A hidden tilt caused by studying only today's winning top-100 companies as if we already knew years ago which companies would still be in the top 100 today.
- **Data drift:** When newer real-world numbers start behaving differently from the older numbers a model learned from—like a weather model trained on summer days suddenly seeing winter storms.

---

## What AlphaFlow can NOT do

- **It is NOT financial advice:** AlphaFlow is an academic decision-support and engineering project built for a university course, not a licensed financial advisor.
- **It does NOT guarantee profit:** Stock markets are noisy and behave very close to a random walk; our own backtest showed that net of trading fees, the weekly ranker did not beat simply buying and holding the KSE-100 index.
- **It uses daily end-of-day data only:** It looks at daily summaries after the market closes, not second-by-second live trading ticks.
- **Public data can be delayed or imperfect:** Free public market feeds can occasionally lag, contain unadjusted stock splits, exclude cash dividends, or have temporary exchange data glitches.
- **Backtests carry survivorship bias and cover one 16-month test window:** Because we only have today's KSE-100 member list applied backward in time, gross returns are inflated and one 16-month period is too short to prove lasting market outperformance.
