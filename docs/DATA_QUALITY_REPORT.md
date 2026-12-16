# AlphaFlow — Stage 1 Data Quality & Live PSX Probe Report

**Generated:** 2026-12-13  
**Data Sources:** Historical KSE-100 CSV (`data/raw/KSE100 200802023.csv`) + Live PSX API (`psxdata==1.2.0`)

---

## 1. Live PSX Data Probe (`psxdata==1.2.0`)

Before building the ingestion pipeline, we probed `psxdata==1.2.0` directly against the Pakistan Stock Exchange (PSX) public endpoints (free, no API key required):

| Endpoint | Result | Columns / Shape | Speed | Observations |
|---|---|---|---|---|
| `psxdata.indices("KSE100")` | Success | 100 rows × 11 cols (`symbol`, `name`, `ldcp`, `current`, `change`, `change_pct`, `idx_weight`, `idx_point`, `volume`, `freefloat_m`, `market_cap_m`) | ~9.6s | Returns all 100 KSE-100 constituents cleanly. |
| `psxdata.symbols()` | Success | 1,077 rows × 6 cols (`symbol`, `name`, `sector_name`, `is_etf`, `is_debt`, `is_gem`) | ~10s | Provides official PSX `sector_name` for every constituent in one call. |
| `psxdata.stocks(symbol, start, end)` | Success (100/100 + `KSE100`) | ~2,460–2,480 rows × 7 cols (`date`, `open`, `high`, `low`, `close`, `volume`, `is_anomaly`) | ~6–10s/ticker (~8.3m total for 100 tickers with 4 polite workers) | History extends ~10 years back (`2016-12-13` to `2026-12-11`). Also works for the `KSE100` index itself. |
| `psxdata.quote(symbol)` | Success | 1 row × 11 cols (`symbol`, `sector`, `volume_avg_30d`, etc.) | ~0.7–6.6s | Works cleanly; `free_float` is sometimes `NaN`. |

### Reliability & Fallback Architecture
- Implemented a pluggable `DataSource` ABC (`src/ingestion/datasource.py`):
  - **`PSXDataReaderSource`** (primary): wraps our integrated `psx-data-reader` (`src/ingestion/psx_reader.py`, adapted from `Sel68/kse-100-alpha/psx-data-reader` with PSX Data Portal `X-Req-Id` token support) to fetch live OHLCV history, symbols, and index constituents directly from `https://dps.psx.com.pk`, backed by local Parquet disk caching (`data/cache/`, TTL 12h) and retries.
  - **`PSXDataSource`** (secondary fallback): wraps `psxdata==1.2.0` with polite rate limiting (`PSX_REQUEST_DELAY_SECONDS=0.5`) and exponential backoff retries.
  - **`CachedOnlyDataSource`**: strictly offline reader for cached Parquet files.
  - **`FallbackChainDataSource`**: tries `PSXDataReaderSource` → `PSXDataSource` → `CachedOnlyDataSource` automatically.
- **Rate-limit behavior:** With 4 concurrent workers and 0.5s polite pacing, all 100 KSE-100 constituents downloaded with **0 failures** and no HTTP 429 blocks.

---

## 2. Historical KSE-100 CSV Inspection (`KSE100 200802023.csv`)

Inspecting the raw 3,473-row CSV uncovered three important real-world data issues:

1. **Mid-file schema shift at row 252:**
   - **Rows 0–251 (`2/24/2022` – `2/28/2023`):** Standard Investing.com schema (`Date` as `M/D/YYYY`, `Price`=Close, `Open`, `High`, `Low`, `Vol.`=blank `NaN`, `Change %`=percentage string with `%`).
   - **Rows 252–3472 (`22-Feb-08` – `23-Feb-21`):** Legacy schema concatenated under the same header, shifted by one column (`Date` as `DD-Mon-YY`, `Price`=Open, `Open`=High, `High`=Low, `Low`=Close, `Vol.`=daily point change, `Change %`=trading volume without `%`).
2. **One-year gap in raw CSV:** No rows exist between `2021-02-23` and `2022-02-24` in the raw CSV.
3. **Reverse chronological order & string numerics:** Commas in prices (`"40,510.37"`), `%` suffixes, and blank `Vol.` fields.

### Resolution
- `src/ingestion/historical_csv.py` detects both schemas automatically (via the `%` marker in `Change %`), remaps columns into canonical `['date', 'symbol', 'open', 'high', 'low', 'close', 'volume']`, parses mixed date formats, sorts chronologically ascending, and deduplicates.
- `merge_index_history()` merges the historical CSV (2008–2023) with official live PSX `KSE100` data (2016–2026), preferring official PSX data on overlapping dates (`2016-12-13` onwards). This **automatically closes the 2021–2022 gap** and provides a continuous **18.8-year** KSE-100 index series (`2008-02-22` to `2026-12-11`).

---

## 3. Post-Ingestion Validation Summary

All datasets pass `validate_ohlcv()` and strict `assert_ohlcv_valid()` checks (`src/ingestion/validation.py`):

| Metric | KSE-100 Index (`kse100_index.parquet`) | KSE-100 Constituents (`kse100_stocks.parquet`) |
|---|---|---|
| Raw rows in | 4,656 | 228,415 |
| Clean validated rows out | 4,656 | 227,593 |
| Unique symbols | 1 (`KSE100`) | 100 (0 failed) |
| Date range | `2008-02-22` to `2026-12-11` | `2016-12-13` to `2026-12-11` |
| Short-history symbols (< 250 trading days) | 0 | 0 |
| Duplicate `(symbol, date)` rows removed | 0 | 0 |
| Future-dated rows removed | 0 | 0 |
| Non-positive price rows removed (`<= 0`) | 0 | **822** |
| Negative volume rows clamped to `0` | 1 | 0 |
| OHLC invariant violations repaired (`high >= max(O,C,L)`, `low <= min(O,C,H)`) | **16** | **737** |
| Extreme single-day jumps flagged (`|ret| > 35%`) | **2** | **26** |
| Large calendar gaps (`> 10 days`, e.g., holidays / halts) | 1 | 414 |

### Exact OHLC Repair Rule (737 Stock Rows, 16 Index Rows)
PSX public feeds occasionally report an `open` or `close` slightly outside the stated daily `[low, high]` tick range (e.g., due to closing-auction adjustments). Whenever `high < max(open, close, low)` or `low > min(open, close, high)`, `validate_ohlcv()` applies the deterministic envelope repair:
- `high = max(open, high, low, close)`
- `low = min(open, high, low, close)`
- Sets `is_ohlc_repaired = True` so repaired rows remain auditable.

### Investigation of the 26 Flagged Extreme Jumps (Corporate Actions)
Inspecting all 26 stock-days with `|daily_return| > 35%` reveals:
- **23 of 26 rows are unambiguous corporate actions** (PSX daily circuit breakers cap normal trading at ±10%, so >35% moves on non-penny stocks indicate unadjusted splits/bonuses/consolidations):
  - **10:1 splits:** `AHCL` (2025-03-27, 9.47×), `SRVI` (2026-08-24, 10.45×)
  - **800% bonus (~9:1):** `MARI` (2024-09-16, 8.50×)
  - **5:1 splits:** `LUCK` (2025-04-28, 4.88×), `SYS` (2025-06-02, 5.26×), `LCI` (2025-07-21, 4.88×), `KOHC` (2025-08-25, 5.08×), `KTML` (2025-09-15, 5.17×), `THCCL` (2025-07-14, 4.89×)
  - **2:1 splits / 100% bonus:** `UBL` (2025-06-23, 2.00×), `BAFL` (2026-04-20, 1.94×), `MTL` (2026-06-22, 1.94×), `COLG` (2023-06-14, 1.90×), `SYS` (2022-03-31, 1.89×), `SRVI` (2021-04-20, 1.95×), `GHNI` (2018-10-12, 2.12×)
  - **Other bonuses/rights/reverse splits:** `BML` (2026-02-02, ~17:1 reverse split), `FHAM` (2024-05-06, ~1:2 reverse split), `FFL` (2017-09-20), `GHGL` (2017-05-04), `ILP` (2023-06-15), `NCPL` (2022-08-29), `PGLC` (2023-06-14)
- **3 of 26 rows are penny-stock moves** in `BML` (2019–2021 when trading at PKR 0.44–2.59, where PSX allows a PKR 1 minimum tick cap).
- **Handling rule:** Flagged via `is_corporate_action = is_extreme_jump & (prev_close >= 5.0)`. To avoid approximate ratio-estimation errors and prevent fake `-80%` training targets or backtest crashes, **any feature window or 5-day forward label crossing a flagged extreme jump is excluded from ML training, evaluation, and backtest returns**.

### Liquidity Filter Rule (ML & Backtest Universe)
- **Day-level flag:** `is_low_liquidity_day = (volume < 1,000)` (0 zero-volume stock-days; 13,898 low-volume stock-days = 6.11%).
- **Stock-level inclusion rule (full mode):** `n_days >= 500` trading days (~2 years) **and** `mean_volume >= 50,000` shares/day.
  - **Result:** **77 / 100** KSE-100 constituents pass (e.g., thinly traded high-price stocks like `UPFL` [70 shares/day], `NESTLE` [380 shares/day], and `PSEL` [1,450 shares/day] are excluded from ML/backtest execution).
  - In `sample` mode (`data/sample/`), `min_days=250` and `min_mean_volume=10,000` so all 10 liquid sample bellwethers pass.

### Methodological Disclosures (Survivorship Bias & Total Return)
- **Survivorship bias:** The constituent list is *today's* KSE-100 membership (as of Dec 2026) applied historically back to 2016. Companies removed from the KSE-100 in earlier years are absent, which can bias historical backtest returns upward.
- **Price returns only (no dividends):** PSX public OHLCV data reflects unadjusted price closes and excludes cash dividends (which are substantial in PSX banks/fertilizers/E&P). Backtest returns therefore represent **price-only returns**, not total returns.

---

## 4. Frozen Offline Sample Dataset (`data/sample/`)

Generated via `src/ingestion/make_samples.py` and committed to Git so CI and unit tests **never** call the live PSX API:
- **Symbols (10 multi-sector bellwethers):** `OGDC`, `PPL`, `HBL`, `MEBL`, `UBL`, `LUCK`, `FFC`, `HUBC`, `SYS`, `BOP`
- **Date range:** `2023-12-11` to `2026-12-11` (~3 years)
- **Rows:** 745 index rows (`kse100_index_sample.csv`), 7,443 stock rows (`kse100_stocks_sample.csv`), 10 constituent rows (`constituents_sample.csv`).

---

## 5. Exploratory Visuals

Generated by `notebooks/01_eda_kse100.ipynb`:
- `docs/figures/eda_kse100_history.png` — KSE-100 long-term index level & 20-day rolling annualized volatility
- `docs/figures/eda_return_distribution.png` — KSE-100 daily return distribution (fat tails)
- `docs/figures/eda_sector_breakdown.png` — Top 12 sectors across the 100 KSE-100 constituents
