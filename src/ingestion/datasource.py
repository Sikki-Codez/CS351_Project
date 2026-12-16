"""Pluggable PSX DataSource interface with rate limiting, retries, caching, and fallback."""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

import pandas as pd

logger = logging.getLogger(__name__)
T = TypeVar("T")


class DataSource(ABC):
    """Abstract interface for fetching Pakistan Stock Exchange (PSX) market data.

    Implementing a clean interface allows swapping `psxdata` (primary) with
    `pypsx` / `pypsx-toolkit` or an offline cache without changing downstream code.
    """

    @abstractmethod
    def get_index_constituents(self, index_name: str = "KSE100") -> pd.DataFrame:
        """Return constituent metadata (symbol, name, weight, market cap) for an index."""

    @abstractmethod
    def get_symbol_metadata(self) -> pd.DataFrame:
        """Return symbol-to-sector mapping for PSX-listed securities."""

    @abstractmethod
    def get_stock_history(
        self,
        symbol: str,
        start: str | None = None,
        end: str | None = None,
    ) -> pd.DataFrame:
        """Return daily OHLCV DataFrame for a stock or index symbol."""

    @abstractmethod
    def get_quote(self, symbol: str) -> pd.DataFrame:
        """Return the latest quote snapshot for a symbol."""


class PSXDataSource(DataSource):
    """Primary PSX source backed by `psxdata` with throttling, retries, and disk cache."""

    def __init__(
        self,
        cache_dir: Path,
        request_delay: float = 0.5,
        max_retries: int = 3,
        backoff_factor: float = 2.0,
        cache_ttl_hours: float = 12.0,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.request_delay = request_delay
        self.max_retries = max_retries
        self.backoff_factor = backoff_factor
        self.cache_ttl_seconds = cache_ttl_hours * 3600.0
        self._last_request_ts: float = 0.0

    def _is_cache_fresh(self, path: Path) -> bool:
        if not path.exists():
            return False
        age = time.time() - path.stat().st_mtime
        return age <= self.cache_ttl_seconds

    def _sleep_if_needed(self) -> None:
        elapsed = time.monotonic() - self._last_request_ts
        if self._last_request_ts > 0 and elapsed < self.request_delay:
            time.sleep(self.request_delay - elapsed)

    def _call_with_retry(self, label: str, fn: Callable[[], T]) -> T:
        last_exc: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                self._sleep_if_needed()
                result = fn()
                self._last_request_ts = time.monotonic()
                return result
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                self._last_request_ts = time.monotonic()
                if attempt < self.max_retries:
                    wait = self.backoff_factor ** (attempt - 1)
                    logger.warning(
                        "PSX call '%s' failed (attempt %d/%d): %s. Retrying in %.1fs...",
                        label,
                        attempt,
                        self.max_retries,
                        exc,
                        wait,
                    )
                    time.sleep(wait)
        raise RuntimeError(
            f"PSX call '{label}' failed after {self.max_retries} attempts"
        ) from last_exc

    def _load_or_fetch(self, cache_key: str, fetcher: Callable[[], pd.DataFrame]) -> pd.DataFrame:
        cache_path = self.cache_dir / f"{cache_key}.parquet"
        if self._is_cache_fresh(cache_path):
            return pd.read_parquet(cache_path)
        df = self._call_with_retry(cache_key, fetcher)
        if isinstance(df, pd.DataFrame) and not df.empty:
            df.to_parquet(cache_path, index=False)
        return df

    def get_index_constituents(self, index_name: str = "KSE100") -> pd.DataFrame:
        import psxdata

        return self._load_or_fetch(
            f"index_{index_name.upper()}",
            lambda: psxdata.indices(index_name.upper()),
        )

    def get_symbol_metadata(self) -> pd.DataFrame:
        import psxdata

        return self._load_or_fetch("psx_symbols", psxdata.symbols)

    def get_stock_history(
        self,
        symbol: str,
        start: str | None = None,
        end: str | None = None,
    ) -> pd.DataFrame:
        import psxdata

        sym = symbol.upper().strip()
        key = f"history_{sym}"
        return self._load_or_fetch(
            key,
            lambda: psxdata.stocks(sym, start=start, end=end),
        )

    def get_quote(self, symbol: str) -> pd.DataFrame:
        import psxdata

        sym = symbol.upper().strip()
        return self._load_or_fetch(f"quote_{sym}", lambda: psxdata.quote(sym))


class PSXDataReaderSource(PSXDataSource):
    """Primary live PSX DataSource powered by the integrated `psx-data-reader` module.

    Fetches official live OHLCV history, symbols, and index constituents directly from
    `https://dps.psx.com.pk` with disk Parquet caching, retries, and polite throttling.
    """

    def __init__(
        self,
        cache_dir: Path,
        request_delay: float = 0.25,
        max_retries: int = 3,
        backoff_factor: float = 2.0,
        cache_ttl_hours: float = 12.0,
    ) -> None:
        super().__init__(
            cache_dir=cache_dir,
            request_delay=request_delay,
            max_retries=max_retries,
            backoff_factor=backoff_factor,
            cache_ttl_hours=cache_ttl_hours,
        )
        from src.ingestion.psx_reader import PSXDataReader

        self._reader = PSXDataReader()

    def get_index_constituents(self, index_name: str = "KSE100") -> pd.DataFrame:
        return self._load_or_fetch(
            f"index_{index_name.upper()}",
            lambda: self._reader.index_constituents(index_name.upper()),
        )

    def get_symbol_metadata(self) -> pd.DataFrame:
        return self._load_or_fetch("psx_symbols", self._reader.tickers)

    def get_stock_history(
        self,
        symbol: str,
        start: str | None = None,
        end: str | None = None,
    ) -> pd.DataFrame:
        from datetime import date

        sym = symbol.upper().strip()
        start_dt = pd.to_datetime(start).date() if start else date(2016, 1, 1)
        end_dt = pd.to_datetime(end).date() if end else date.today()
        return self._load_or_fetch(
            f"history_{sym}",
            lambda: self._reader.stocks(sym, start=start_dt, end=end_dt),
        )

    def get_quote(self, symbol: str) -> pd.DataFrame:
        from datetime import date, timedelta

        sym = symbol.upper().strip()
        today = date.today()
        recent = self._reader.stocks(sym, start=today - timedelta(days=14), end=today)
        return recent.tail(1).reset_index(drop=True)


class PyPSXFallbackDataSource(DataSource):
    """Fallback DataSource adapter for `pypsx` / `pypsx-toolkit` (optional dependency).

    Provides a drop-in swap when `psxdata` is unavailable or rate-limited.
    """

    def __init__(self) -> None:
        try:
            import pypsx  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "PyPSXFallbackDataSource requires the optional 'pypsx' package. "
                "Install it or use PSXDataSource / CachedOnlyDataSource."
            ) from exc
        self._pypsx = pypsx

    def get_index_constituents(self, index_name: str = "KSE100") -> pd.DataFrame:
        if hasattr(self._pypsx, "get_index_constituents"):
            return pd.DataFrame(self._pypsx.get_index_constituents(index_name))
        raise NotImplementedError("Installed pypsx version does not expose get_index_constituents")

    def get_symbol_metadata(self) -> pd.DataFrame:
        if hasattr(self._pypsx, "get_symbols"):
            return pd.DataFrame(self._pypsx.get_symbols())
        return pd.DataFrame(columns=["symbol", "name", "sector_name"])

    def get_stock_history(
        self,
        symbol: str,
        start: str | None = None,
        end: str | None = None,
    ) -> pd.DataFrame:
        if hasattr(self._pypsx, "get_history"):
            df = pd.DataFrame(self._pypsx.get_history(symbol, start=start, end=end))
            return df
        raise NotImplementedError("Installed pypsx version does not expose get_history")

    def get_quote(self, symbol: str) -> pd.DataFrame:
        if hasattr(self._pypsx, "get_quote"):
            return pd.DataFrame([self._pypsx.get_quote(symbol)])
        raise NotImplementedError("Installed pypsx version does not expose get_quote")


class CachedOnlyDataSource(DataSource):
    """Strictly offline DataSource that reads previously cached parquet files only."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = Path(cache_dir)

    def _read_cache(self, cache_key: str) -> pd.DataFrame:
        path = self.cache_dir / f"{cache_key}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"Offline cache miss for '{cache_key}' at {path}")
        return pd.read_parquet(path)

    def get_index_constituents(self, index_name: str = "KSE100") -> pd.DataFrame:
        return self._read_cache(f"index_{index_name.upper()}")

    def get_symbol_metadata(self) -> pd.DataFrame:
        return self._read_cache("psx_symbols")

    def get_stock_history(
        self,
        symbol: str,
        start: str | None = None,
        end: str | None = None,
    ) -> pd.DataFrame:
        df = self._read_cache(f"history_{symbol.upper().strip()}")
        if "date" in df.columns:
            dates = pd.to_datetime(df["date"])
            if start:
                df = df[dates >= pd.to_datetime(start)]
            if end:
                df = df[dates <= pd.to_datetime(end)]
        return df.reset_index(drop=True)

    def get_quote(self, symbol: str) -> pd.DataFrame:
        return self._read_cache(f"quote_{symbol.upper().strip()}")


class FallbackChainDataSource(DataSource):
    """Tries an ordered list of DataSource instances, falling back on any error."""

    def __init__(self, sources: list[DataSource]) -> None:
        if not sources:
            raise ValueError("FallbackChainDataSource requires at least one DataSource")
        self.sources = sources

    def _run(self, method_name: str, *args: object, **kwargs: object) -> pd.DataFrame:
        errors: list[str] = []
        for src in self.sources:
            try:
                return getattr(src, method_name)(*args, **kwargs)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{type(src).__name__}: {exc}")
                logger.warning("DataSource %s.%s failed: %s", type(src).__name__, method_name, exc)
        raise RuntimeError(f"All DataSources failed for {method_name}: {'; '.join(errors)}")

    def get_index_constituents(self, index_name: str = "KSE100") -> pd.DataFrame:
        return self._run("get_index_constituents", index_name=index_name)

    def get_symbol_metadata(self) -> pd.DataFrame:
        return self._run("get_symbol_metadata")

    def get_stock_history(
        self,
        symbol: str,
        start: str | None = None,
        end: str | None = None,
    ) -> pd.DataFrame:
        return self._run("get_stock_history", symbol, start=start, end=end)

    def get_quote(self, symbol: str) -> pd.DataFrame:
        return self._run("get_quote", symbol)
