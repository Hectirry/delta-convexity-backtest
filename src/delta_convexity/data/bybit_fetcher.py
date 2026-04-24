"""Bybit V5 spot 1-minute kline fetcher.

Uses the public REST endpoint ``/v5/market/kline`` with ``category=spot`` — no key, no
credentials, historical data only. The V5 endpoint returns entries in DESCENDING order
by startTime; this fetcher reverses them so downstream code is time-ordered.

The fetcher emits polars DataFrames in the canonical schema defined in
``data/cache.py``. Downstream modules never touch ``requests`` or Bybit-formatted
payloads.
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

SOURCE: Source = "bybit"
BASE_URL = "https://api.bybit.com/v5/market/kline"
CATEGORY = "spot"
INTERVAL = "1"                # minutes
MAX_LIMIT = 1000
REQUEST_TIMEOUT_S = 15


# --------------------------------------------------------------------------------------
# Retry configuration
# --------------------------------------------------------------------------------------
class BybitRateLimitError(RuntimeError):
    pass


class BybitTransientError(RuntimeError):
    pass


class BybitAPIError(RuntimeError):
    """Non-retryable: Bybit returned a ``retCode != 0`` indicating a permanent problem."""


_RETRYABLE = (BybitRateLimitError, BybitTransientError, requests.Timeout)


@retry(
    retry=retry_if_exception_type(_RETRYABLE),
    wait=wait_exponential(multiplier=2, min=2, max=60),
    stop=stop_after_attempt(6),
    reraise=True,
)
def _http_get(session: requests.Session, params: dict[str, Any]) -> list[list[Any]]:
    """Single call to /v5/market/kline with retries on 429/5xx. 4xx (other) raises.

    Returns the ``result.list`` entries as-is (strings). Validation/conversion happens
    in ``_rows_to_frame``.
    """
    resp = session.get(BASE_URL, params=params, timeout=REQUEST_TIMEOUT_S)
    if resp.status_code == 429:
        raise BybitRateLimitError(f"429 rate-limited; Retry-After={resp.headers.get('Retry-After')}")
    if 500 <= resp.status_code < 600:
        raise BybitTransientError(f"{resp.status_code} from {BASE_URL}: {resp.text[:200]}")
    resp.raise_for_status()

    payload = resp.json()
    if not isinstance(payload, dict):
        raise BybitTransientError(f"unexpected payload shape: {type(payload).__name__}")
    ret_code = payload.get("retCode")
    if ret_code != 0:
        raise BybitAPIError(f"retCode={ret_code} retMsg={payload.get('retMsg')!r}")
    result = payload.get("result") or {}
    rows = result.get("list") or []
    if not isinstance(rows, list):
        raise BybitTransientError(f"result.list not a list: {type(rows).__name__}")
    return rows


# --------------------------------------------------------------------------------------
# Payload -> canonical frame
# --------------------------------------------------------------------------------------
def _rows_to_frame(rows: Iterable[list[Any]]) -> pl.DataFrame:
    """Convert Bybit kline rows into a canonical-schema frame.

    V5 spot kline entry layout (all strings):
        [startTime_ms, open, high, low, close, volume, turnover]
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

    Paginates forward using ``start`` and advances by the last received timestamp.
    Bybit returns results in descending order; each page is reversed before being
    accumulated.
    """
    day_start_ms = int(datetime(d.year, d.month, d.day, tzinfo=timezone.utc).timestamp()) * 1000
    day_end_ms = day_start_ms + SECONDS_PER_DAY * 1000

    sess = session or requests.Session()
    collected: list[list[Any]] = []
    cursor_ms = day_start_ms

    while cursor_ms < day_end_ms:
        params = {
            "category": CATEGORY,
            "symbol": SYMBOL,
            "interval": INTERVAL,
            "start": cursor_ms,
            "end": day_end_ms - 1,
            "limit": MAX_LIMIT,
        }
        page = _http_get(sess, params)
        if not page:
            break
        # Bybit returns descending by startTime; reverse for forward iteration.
        page_asc = list(reversed(page))
        collected.extend(page_asc)

        last_open_ms = int(page_asc[-1][0])
        next_cursor = last_open_ms + 60_000
        if next_cursor <= cursor_ms:
            raise RuntimeError(
                f"Bybit fetcher failed to advance cursor (cursor_ms={cursor_ms}, "
                f"last_open_ms={last_open_ms})"
            )
        cursor_ms = next_cursor
        if len(page_asc) < MAX_LIMIT:
            break

    frame = _rows_to_frame(collected)
    frame = frame.unique(subset=["ts_open_s"]).sort("ts_open_s")
    if frame.height != EXPECTED_MINUTES_PER_DAY:
        logger.warning(
            "Bybit %s: got %d klines (expected %d) — data gap or partial day",
            d.isoformat(),
            frame.height,
            EXPECTED_MINUTES_PER_DAY,
        )
    return frame


def ensure_cached_day(d: date, *, session: requests.Session | None = None) -> bool:
    if day_exists(SOURCE, d):
        return False
    frame = fetch_day(d, session=session)
    if frame.is_empty():
        logger.error("Bybit %s: empty frame, refusing to cache", d.isoformat())
        return False
    write_day(SOURCE, d, frame)
    return True


def ensure_cached_range(days: Iterable[date], *, session: requests.Session | None = None) -> int:
    sess = session or requests.Session()
    fetched = 0
    for d in days:
        if ensure_cached_day(d, session=sess):
            fetched += 1
    return fetched
