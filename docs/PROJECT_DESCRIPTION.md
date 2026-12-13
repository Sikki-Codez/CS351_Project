# AlphaFlow — Plain-Language Project Description

## What AlphaFlow is

AlphaFlow is a university software and artificial intelligence project built for Pakistan's main stock market, the Pakistan Stock Exchange (specifically its top 100 companies, called the KSE-100). Its job is to collect daily stock prices, clean up messy records, and prepare that data so computer models can study patterns and assist with market analysis. Right now, AlphaFlow has finished its foundation: it can gather nearly 19 years of KSE-100 index history alongside 10 years of daily prices for all 100 top Pakistani companies, fix broken records, and keep a small practice copy for fast offline testing. In upcoming stages, we will teach it to make forecasts, serve answers through a web service, update itself automatically, and package everything cleanly.

## How it works, step by step

1. **Gather old and new market prices:** AlphaFlow reads a saved historical file of the KSE-100 index (going back to 2008) and fetches up-to-date daily closing prices from the Pakistan Stock Exchange for the index and its 100 member companies.
2. **Clean and check the numbers:** It fixes mismatched columns, sorts dates in order, removes impossible prices (like zero or negative numbers), repairs mismatched daily highs and lows, and marks unusually huge one-day jumps.
3. **Save a clean master copy and a small test copy:** It stores the full cleaned dataset locally for training, and creates a small 10-company, 3-year practice copy so automated tests can run quickly without needing the internet.
4. *(Coming in later stages)* Train machine learning models, serve results through a web interface, run automated daily updates, and package the whole system in a portable box.

---

## Stage 1: Building a clean foundation and gathering PSX market data

**What we added:**  
We set up a fresh, well-organized project workspace and archived an older project safely on a separate backup branch. We built a polite data collector that downloads daily prices for all 100 companies in the KSE-100 index and combines them with a historical KSE-100 file going back to February 2008—giving us 4,656 trading days for the index and 227,593 daily stock records across all 100 companies with zero failed downloads. While checking the old file, we caught a hidden formatting mix-up where older rows had shifted columns and a missing year in 2021–2022, and our cleaner fixed both automatically by blending in official exchange records. We also built an automated checker that caught and fixed 737 mismatched daily high/low prices, removed 822 invalid zero/negative price rows, and saved a small 10-stock offline sample plus an exploratory notebook and automated tests.

**Why it matters:**  
Machine learning models are only as trustworthy as the data fed into them—if broken prices or shifted columns slip in, every prediction later will be misleading. Caching data locally and keeping a small offline sample also means we can test our work reliably in seconds without bothering the stock exchange's servers.

**In one line:**  
AlphaFlow now collects, cleans, verifies, and stores nearly 19 years of KSE-100 index data and 10 years of daily prices for all 100 constituent stocks.

---

## Words explained

- **KSE-100:** A scoreboard tracking the 100 largest and most active companies listed on the Pakistan Stock Exchange.
- **OHLCV:** Five basic daily numbers for a stock: **O**pen (starting price), **H**igh (highest price of the day), **L**ow (lowest price), **C**lose (ending price), and **V**olume (how many shares were traded).
- **API (Application Programming Interface):** A structured doorway that lets one computer program politely ask another service (like the stock exchange) for data instead of a human clicking around a website.
- **Cache:** A local pantry where downloaded data is saved temporarily, so the program does not have to fetch the exact same information from the internet over and over.
- **Pipeline:** An assembly line of small steps—such as downloading, cleaning, checking, and saving—that runs in a fixed order from start to finish.
- **Unit test:** A small automated check that makes sure one specific piece of code still works properly every time we make a change.

---

## What AlphaFlow can NOT do

- **It is NOT financial advice:** AlphaFlow is an academic decision-support and engineering project built for a university course, not a licensed financial advisor.
- **It does NOT guarantee profit:** Stock markets are noisy and behave very close to a random walk; no computer model can reliably predict sudden news, policy changes, or market crashes.
- **It uses daily end-of-day data only:** It looks at daily summaries after the market closes, not second-by-second live trading ticks.
- **Public data can be delayed or imperfect:** Free public market feeds can occasionally lag, contain unadjusted stock splits, or have temporary exchange data glitches.
