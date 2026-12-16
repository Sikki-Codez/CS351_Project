"""Live Pakistan Stock Exchange (PSX) data reader adapted from `psx-data-reader`.

Source: https://github.com/Sel68/kse-100-alpha (psx-data-reader/src/psx/web.py)
Upgraded with PSX Data Portal `X-Req-Id` session token support, safe date-range
generation, and bug fixes (separate `data`/`futures` lists, empty-table guards).
"""

from __future__ import annotations

import logging
import re
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime
from typing import Any

import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup
from dateutil.relativedelta import relativedelta

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"""_k["']?\s*[:=]\s*["']([^"']+)""")


class PSXDataReader:
    """Direct reader for official PSX Data Portal (`https://dps.psx.com.pk`)."""

    headers = ["TIME", "OPEN", "HIGH", "LOW", "CLOSE", "VOLUME"]

    def __init__(self, timeout: float = 20.0, max_workers: int = 4) -> None:
        self._base = "https://dps.psx.com.pk"
        self._history = f"{self._base}/historical"
        self._symbols = f"{self._base}/symbols"
        self._indices = f"{self._base}/indices"
        self._timeout = timeout
        self._max_workers = max_workers
        self._local = threading.local()
        self._token_lock = threading.Lock()
        self._token: str = ""
        self._token_ts: float = 0.0
        self._token_ttl: float = 240.0

    @property
    def session(self) -> requests.Session:
        if not hasattr(self._local, "session"):
            sess = requests.Session()
            sess.headers.update(
                {
                    "User-Agent": (
                        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                        "(KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
                    ),
                    "Referer": f"{self._base}/",
                    "X-Requested-With": "XMLHttpRequest",
                }
            )
            self._local.session = sess
        return self._local.session

    def _get_req_token(self, force_refresh: bool = False) -> str:
        """Fetch and cache the PSX Data Portal `X-Req-Id` token embedded in `/`."""
        now = time.monotonic()
        if not force_refresh and self._token and (now - self._token_ts) < self._token_ttl:
            return self._token
        with self._token_lock:
            now = time.monotonic()
            if not force_refresh and self._token and (now - self._token_ts) < self._token_ttl:
                return self._token
            resp = self.session.get(f"{self._base}/", timeout=self._timeout)
            resp.raise_for_status()
            match = _TOKEN_RE.search(resp.text)
            self._token = match.group(1) if match else ""
            self._token_ts = time.monotonic()
            return self._token

    def _auth_headers(self) -> dict[str, str]:
        token = self._get_req_token()
        return {"X-Req-Id": token} if token else {}

    def tickers(self) -> pd.DataFrame:
        """Fetch live PSX symbol & sector metadata from `/symbols`."""
        resp = self.session.get(self._symbols, headers=self._auth_headers(), timeout=self._timeout)
        if resp.status_code in (403, 404):
            resp = self.session.get(
                self._symbols,
                headers={"X-Req-Id": self._get_req_token(force_refresh=True)},
                timeout=self._timeout,
            )
        resp.raise_for_status()
        df = pd.DataFrame(resp.json())
        if "sectorName" in df.columns and "sector_name" not in df.columns:
            df = df.rename(columns={"sectorName": "sector_name"})
        if "symbol" in df.columns:
            df["symbol"] = df["symbol"].astype(str).str.upper().str.strip()
        return df

    def index_constituents(self, index_name: str = "KSE100") -> pd.DataFrame:
        """Fetch live index constituents table from `/indices/{index_name}`."""
        url = f"{self._indices}/{index_name.upper().strip()}"
        resp = self.session.get(url, headers=self._auth_headers(), timeout=self._timeout)
        if resp.status_code in (403, 404):
            resp = self.session.get(
                url,
                headers={"X-Req-Id": self._get_req_token(force_refresh=True)},
                timeout=self._timeout,
            )
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, features="html.parser")
        table = soup.find("table")
        if table is None:
            return pd.DataFrame(columns=["symbol", "name"])
        raw_headers = [th.get_text(strip=True).lower() for th in table.select("thead th")]
        rows: list[dict[str, Any]] = []
        for tr in table.select("tbody tr"):
            cells = [td.get_text(strip=True) for td in tr.select("td")]
            if not cells:
                continue
            row = dict(zip(raw_headers, cells, strict=False))
            rows.append(row)
        df = pd.DataFrame(rows)
        if "symbol" in df.columns:
            df["symbol"] = df["symbol"].astype(str).str.upper().str.strip()
        return df

    def daterange(self, start: date, end: date) -> list[date]:
        """Generate first-of-month dates covering every month from `start` through `end`."""
        current = date(start.year, start.month, 1)
        last_month = date(end.year, end.month, 1)
        dates: list[date] = []
        while current <= last_month:
            dates.append(current)
            current = current + relativedelta(months=1)
        return dates or [date(start.year, start.month, 1)]

    def toframe(self, soup: BeautifulSoup) -> pd.DataFrame:
        """Parse HTML rows returned by PSX `/historical` into an OHLCV DataFrame."""
        stocks: dict[str, list[Any]] = defaultdict(list)
        for row in soup.select("tr"):
            cols = [col.get_text(strip=True) for col in row.select("td")]
            if len(cols) < len(self.headers):
                continue
            try:
                parsed_date = datetime.strptime(cols[0], "%b %d, %Y")
            except ValueError:
                continue
            stocks["TIME"].append(parsed_date)
            for key, value in zip(self.headers[1:], cols[1:], strict=False):
                stocks[key].append(value)

        if not stocks["TIME"]:
            return pd.DataFrame(columns=self.headers[1:], index=pd.DatetimeIndex([], name="TIME"))
        return pd.DataFrame(stocks, columns=self.headers).set_index("TIME")

    def download(self, symbol: str, dt: date) -> pd.DataFrame:
        """Download one calendar month of OHLCV data for `symbol`."""
        post = {"month": dt.month, "year": dt.year, "symbol": symbol.upper().strip()}
        resp = self.session.post(
            self._history, data=post, headers=self._auth_headers(), timeout=self._timeout
        )
        if resp.status_code in (403, 404):
            resp = self.session.post(
                self._history,
                data=post,
                headers={"X-Req-Id": self._get_req_token(force_refresh=True)},
                timeout=self._timeout,
            )
        if resp.status_code != 200:
            return pd.DataFrame(columns=self.headers[1:], index=pd.DatetimeIndex([], name="TIME"))
        soup = BeautifulSoup(resp.text, features="html.parser")
        return self.toframe(soup)

    def preprocess(self, frames: list[pd.DataFrame]) -> pd.DataFrame:
        """Concatenate monthly frames, sort ascending by date, and coerce numeric columns."""
        non_empty = [f for f in frames if isinstance(f, pd.DataFrame) and not f.empty]
        if not non_empty:
            return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])
        data = pd.concat(non_empty)
        data = data[~data.index.duplicated(keep="last")].sort_index()
        data = data.rename(columns=str.lower)
        for col in ["open", "high", "low", "close", "volume"]:
            if col in data.columns:
                cleaned = data[col].astype(str).str.replace(",", "", regex=False).str.strip()
                data[col] = pd.to_numeric(cleaned, errors="coerce").astype(np.float64)
        data.index.name = "date"
        return data.reset_index()

    def get_psx_data(self, symbol: str, dates: list[date]) -> pd.DataFrame:
        """Fetch all requested months for a single symbol concurrently."""
        frames: list[pd.DataFrame] = []
        with ThreadPoolExecutor(max_workers=min(self._max_workers, max(1, len(dates)))) as pool:
            futures = [pool.submit(self.download, symbol, dt) for dt in dates]
            for fut in as_completed(futures):
                frames.append(fut.result())
        return self.preprocess(frames)

    def stocks(
        self,
        tickers: str | list[str],
        start: date,
        end: date,
    ) -> pd.DataFrame:
        """Fetch daily OHLCV history for one symbol or a list of symbols in [start, end]."""
        symbols = [tickers] if isinstance(tickers, str) else list(tickers)
        dates = self.daterange(start, end)
        start_ts = pd.Timestamp(start)
        end_ts = pd.Timestamp(end)

        results: list[pd.DataFrame] = []
        for sym in symbols:
            df = self.get_psx_data(sym, dates)
            if not df.empty:
                df = df[(df["date"] >= start_ts) & (df["date"] <= end_ts)].copy()
                df["symbol"] = sym.upper().strip()
            results.append(df)

        if len(results) == 1:
            return results[0].reset_index(drop=True)
        non_empty = [r for r in results if not r.empty]
        return (
            pd.concat(non_empty, ignore_index=True)
            if non_empty
            else pd.DataFrame(columns=["date", "symbol", "open", "high", "low", "close", "volume"])
        )


data_reader = PSXDataReader()
