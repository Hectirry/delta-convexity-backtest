"""Binance spot 1-minute kline fetcher.

Uses the public REST endpoint ``/api/v3/klines`` — no API key, no credentials, only
historical market data. The endpoint weight is 2 per call; the conservative 600 req/min
bucket used here is well below the 1200 weight/min limit.

The fetcher emits polars DataFrames in the canonical schema defined in
``data/cache.py`` and is the only Binance-specific code in the project. Downstream
modules never touch ``requests`` or Binance-formatted payloads.
"""

from __future__ import annotations

import logging
from datetime import date, datetime, timezone
from typing import Any, Iterable

import polars as pl
import requests
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from delta_convexity.config import SYMBOL
from delta_convexity.data.cache import (
    CANONICAL_SCHEMA,
    EXPECTED_MINUTES_PER_DAY,
    SECONDS_PER_DAY,
    Source,
    day_exists,
    write_day,
)

logger = logging.getLogger(__name__)

SOURCE: Source = "binance"
BASE_URL = "https://api.binance.com/api/v3/klines"
INTERVAL = "1m"
MAX_LIMIT = 1000              # Binance hard cap per request
REQUEST_TIMEOUT_S = 15


# --------------------------------------------------------------------------------------
# Retry configuration
# --------------------------------------------------------------------------------------
class BinanceRateLimitError(RuntimeError):
    pass


class BinanceTransientError(RuntimeError):
    pass


_RETRYABLE = (BinanceRateLimitError, BinanceTransientError, requests.Timeout)


@retry(
    retry=retry_if_exception_type(_RETRYABLE),
    wait=wait_exponential(multiplier=2, min=2, max=60),
    stop=stop_after_attempt(6),
    reraise=True,
)
def _http_get(session: requests.Session, params: dict[str, Any]) -> list[list[Any]]:
    """Single call to /api/v3/klines with retries on 418/429/5xx. 4xx (other) raises."""
    resp = session.get(BASE_URL, params=params, timeout=REQUEST_TIMEOUT_S)
    if resp.status_code in (418, 429):
        retry_after = resp.headers.get("Retry-After", "unknown")
        raise BinanceRateLimitError(f"{resp.status_code} rate-limited (Retry-After={retry_after})")
    if 500 <= resp.status_code < 600:
        raise BinanceTransientError(f"{resp.status_code} from {BASE_URL}: {resp.text[:200]}")
    resp.raise_for_status()
    data = resp.json()
    if not isinstance(data, list):
        raise BinanceTransientError(f"unexpected payload shape: {type(data).__name__}")
    return data


# --------------------------------------------------------------------------------------
# Payload -> canonical frame
# --------------------------------------------------------------------------------------
def _rows_to_frame(rows: Iterable[list[Any]]) -> pl.DataFrame:
    """Convert Binance kline rows into a canonical-schema frame.

    Binance kline entry layout:
        [open_time_ms, open, high, low, close, volume, close_time_ms,
         quote_vol, n_trades, taker_buy_base, taker_buy_quote, ignore]
    """
    data = {"ts_open_s": [], "open": [], "high": [], "low": [], "close": [], "volume": []}
    for r in rows:
        data["ts_open_s"].append(int(r[0]) // 1000)
        data["open"].append(float(r[1]))
        data["high"].append(float(r[2]))
        data["low"].append(float(r[3]))
        data["close"].append(float(r[4]))
        data["volume"].append(float(r[5]))
    return pl.DataFrame(data, schema=CANONICAL_SCHEMA)


# --------------------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------------------
def fetch_day(d: date, *, session: requests.Session | None = None) -> pl.DataFrame:
    """Return all 1-minute klines for a single UTC day, in canonical schema.

    A full UTC day contains 1440 klines. If Binance returns fewer — due to an exchange
    outage or data hole — the partial frame is still returned; the caller decides how to
    treat partial coverage. This function does not write to disk.
    """
    day_start_ms = int(datetime(d.year, d.month, d.day, tzinfo=timezone.utc).timestamp()) * 1000
    day_end_ms = day_start_ms + SECONDS_PER_DAY * 1000

    sess = session or requests.Session()
    rows: list[list[Any]] = []
    cursor_ms = day_start_ms

    while cursor_ms < day_end_ms:
        params = {
            "symbol": SYMBOL,
            "interval": INTERVAL,
            "startTime": cursor_ms,
            "endTime": day_end_ms - 1,
            "limit": MAX_LIMIT,
        }
        page = _http_get(sess, params)
        if not page:
            break
        rows.extend(page)
        last_open_ms = int(page[-1][0])
        next_cursor = last_open_ms + 60_000  # next minute
        if next_cursor <= cursor_ms:  # defensive: would loop forever
            raise RuntimeError(
                f"Binance fetcher failed to advance cursor (cursor_ms={cursor_ms}, "
                f"last_open_ms={last_open_ms})"
            )
        cursor_ms = next_cursor
        if len(page) < MAX_LIMIT:
            break  # reached the end of this day

    frame = _rows_to_frame(rows)
    frame = frame.unique(subset=["ts_open_s"]).sort("ts_open_s")
    if frame.height != EXPECTED_MINUTES_PER_DAY:
        logger.warning(
            "Binance %s: got %d klines (expected %d) — data gap or partial day",
            d.isoformat(),
            frame.height,
            EXPECTED_MINUTES_PER_DAY,
        )
    return frame


def ensure_cached_day(d: date, *, session: requests.Session | None = None) -> bool:
    """Fetch and write the day if not already cached. Returns True when a fetch happened.

    Idempotent: if the file already exists, returns False without hitting the network.
    """
    if day_exists(SOURCE, d):
        return False
    frame = fetch_day(d, session=session)
    if frame.is_empty():
        logger.error("Binance %s: empty frame, refusing to cache", d.isoformat())
        return False
    write_day(SOURCE, d, frame)
    return True


def ensure_cached_range(days: Iterable[date], *, session: requests.Session | None = None) -> int:
    """Ensure every day in ``days`` is cached. Returns the count of days newly fetched."""
    sess = session or requests.Session()
    fetched = 0
    for d in days:
        if ensure_cached_day(d, session=sess):
            fetched += 1
    return fetched
