# AlphaFlow — Plain-Language Project Description

## What AlphaFlow is

AlphaFlow is a university software and artificial intelligence project built for Pakistan's main stock market, the Pakistan Stock Exchange (specifically its top 100 companies, called the KSE-100). Its job is to collect daily stock prices, clean up messy records, train seven different families of machine learning models to study market behavior, and test whether those predictions would have worked in a realistic simulated trading test. Right now, AlphaFlow has completed its data foundation and its entire machine learning and backtesting engine: it cleans nearly 19 years of index data and 10 years of stock data, runs all seven required AI tasks with strict anti-cheating time splits, and logs honest performance results and charts. In upcoming stages, we will wrap these models in a web service (API), automate daily updates, and package everything cleanly in a portable container.

## How it works, step by step

1. **Gather old and new market prices:** AlphaFlow reads a saved historical file of the KSE-100 index (going back to 2008) and fetches up-to-date daily closing prices from the Pakistan Stock Exchange for the index and its 100 member companies.
2. **Clean and check the numbers:** It fixes mismatched columns, sorts dates in order, removes impossible prices (like zero or negative numbers), repairs mismatched daily highs and lows, filters out thinly traded stocks, and flags sudden price jumps caused by stock splits or bonus shares so they do not confuse the models.
3. **Create strictly past-only clues (features):** For each trading day, it summarizes recent price trends, volatility (how jumpy a stock is), trading volume, and overall market mood using *only* information already known on or before that day.
4. **Train and compare seven AI models:** It tests simple baseline methods against stronger machine learning models across forecasting, up/down direction, return and risk estimation, stock grouping, factor compression, market event rules, and similar-stock recommendations—leaving a 5-trading-day buffer gap between training, tuning, and testing periods so no future information leaks backward.
5. **Run an honest simulated portfolio test (backtest):** Every week during the unseen test period, it picks the top 10 predicted stocks, subtracts realistic trading fees, and compares the result against simply buying and holding the KSE-100 index.
6. *(Coming in later stages)* Serve answers through a web service, run automated daily updates, and package the whole system in a portable box.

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
First, we investigated the 26 unusually large single-day price jumps from Stage 1 and confirmed that 23 of them were real corporate events like 5-for-1 or 2-for-1 stock splits (for example in Lucky Cement, Systems Ltd, and UBL), so we automatically exclude days around those splits from confusing our models. We also added a liquidity filter so only actively traded companies (77 out of 100 KSE-100 stocks) enter the models and trading test. Then we built and compared simple baselines against stronger models across all seven required AI tasks: next-day index forecasting, next-week up/down direction (where the honest test score was right around 51 out of 100, showing how close stock markets are to a coin flip), next-week return and risk estimation (where volatility was much more predictable than price direction), stock grouping and market stress detection, principal-component factor analysis (where 10 factors capture about half of all daily stock movements), market event association rules (confirming Apriori and FP-Growth find the exact same rules), and a content-based similar-stock recommender that more than doubled our baseline's sector accuracy. Finally, our weekly simulated trading test showed an eye-opening real-world lesson: before trading fees, picking the top 10 predicted stocks gained about 53% versus 29% for the KSE-100 index, but after paying a 0.25% trading fee on frequent weekly trades, the net gain dropped to about 21%—trailing simple buy-and-hold.

**Why it matters:**  
Stock markets are notoriously hard to beat, and sloppy machine learning often looks amazing on paper only because it accidentally peeks into the future or ignores trading fees. By using strict chronological splits with a 5-day safety gap, excluding stock-split distortions, and charging realistic trading costs, AlphaFlow gives honest, trustworthy numbers that we can defend in real life.

**In one line:**  
AlphaFlow now trains, versions, and compares all seven AI model families and runs an honest weekly trading simulation with fees and full charts.

---

## Words explained

- **KSE-100:** A scoreboard tracking the 100 largest and most active companies listed on the Pakistan Stock Exchange.
- **OHLCV:** Five basic daily numbers for a stock: **O**pen (starting price), **H**igh (highest price of the day), **L**ow (lowest price), **C**lose (ending price), and **V**olume (how many shares were traded).
- **API (Application Programming Interface):** A structured doorway that lets one computer program politely ask another service (like the stock exchange) for data instead of a human clicking around a website.
- **Cache:** A local pantry where downloaded data is saved temporarily, so the program does not have to fetch the exact same information from the internet over and over.
- **Pipeline:** An assembly line of small steps—such as downloading, cleaning, checking, and saving—that runs in a fixed order from start to finish.
- **Unit test:** A small automated check that makes sure one specific piece of code still works properly every time we make a change.
- **Model:** A computer program that learns patterns from past examples so it can make educated guesses on new data.
- **Baseline:** A very simple starting method (like guessing tomorrow's price will be the same as today's) used as a yardstick to see whether a fancier AI model actually helps.
- **Overfitting:** When a model memorizes past quirks instead of learning real patterns—like a student who memorizes old exam answers word-for-word and then struggles on a new test.
- **Embargo gap:** A small waiting buffer (here, 5 trading days) left between the study period and the test period so overlapping multi-day answers never accidentally leak from the future into training.
- **Backtest:** A historical "what-if" replay that tests how a trading idea would have performed on past unseen data after subtracting trading fees.
- **Survivorship bias:** A hidden tilt caused by studying only today's winning top-100 companies as if we already knew years ago which companies would still be in the top 100 today.

---

## What AlphaFlow can NOT do

- **It is NOT financial advice:** AlphaFlow is an academic decision-support and engineering project built for a university course, not a licensed financial advisor.
- **It does NOT guarantee profit:** Stock markets are noisy and behave very close to a random walk; no computer model can reliably predict sudden news, policy changes, or market crashes.
- **It uses daily end-of-day data only:** It looks at daily summaries after the market closes, not second-by-second live trading ticks.
- **Public data can be delayed or imperfect:** Free public market feeds can occasionally lag, contain unadjusted stock splits, exclude cash dividends, or have temporary exchange data glitches.
- **Backtests carry survivorship bias:** Because we only have today's KSE-100 member list applied backward in time, historical trading simulations exclude companies that were dropped from the index in earlier years.
