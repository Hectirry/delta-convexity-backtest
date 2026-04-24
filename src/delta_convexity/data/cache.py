"""On-disk parquet cache for 1-minute BTCUSDT klines.

Layout
------
One parquet file per (source, UTC calendar day):

    $BACKTEST_CACHE_DIR/<source>/daily/<YYYY-MM-DD>.parquet

Each file contains the 1440 klines whose open timestamp falls in that UTC day.
Days are self-contained and idempotent: either the file exists and is complete, or
it is missing. Partial days are never written — a failed fetch leaves no artifact.

Canonical schema
----------------
Both Binance and Bybit writers convert to this schema; the backtest never reads
source-specific column names. Keeping one schema means the loop treats the two
sources symmetrically.
"""

from __future__ import annotations

import logging
import os
import tempfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Iterator, Literal

import polars as pl

from delta_convexity.config import cache_dir

logger = logging.getLogger(__name__)

Source = Literal["binance", "bybit"]
VALID_SOURCES: tuple[Source, ...] = ("binance", "bybit")


CANONICAL_SCHEMA: dict[str, pl.DataType] = {
    "ts_open_s": pl.Int64,
    "open": pl.Float64,
    "high": pl.Float64,
    "low": pl.Float64,
    "close": pl.Float64,
    "volume": pl.Float64,
}

SECONDS_PER_DAY = 86_400
SECONDS_PER_MINUTE = 60
EXPECTED_MINUTES_PER_DAY = SECONDS_PER_DAY // SECONDS_PER_MINUTE  # 1440


# --------------------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------------------
def day_path(source: Source, d: date) -> Path:
    if source not in VALID_SOURCES:
        raise ValueError(f"source must be one of {VALID_SOURCES}, got {source!r}")
    return cache_dir() / source / "daily" / f"{d.isoformat()}.parquet"


def day_exists(source: Source, d: date) -> bool:
    return day_path(source, d).is_file()


def iter_days(start_ts: int, end_ts: int) -> Iterator[date]:
    """UTC calendar days spanning [start_ts, end_ts). The last day is included only if
    it contains at least one second of the range."""
    if end_ts <= start_ts:
        return
    start_d = datetime.fromtimestamp(start_ts, tz=timezone.utc).date()
    # ``end_ts - 1`` because a range ending exactly on midnight should not include the
    # next UTC day (no klines in [00:00, 00:00) on that day).
    end_d = datetime.fromtimestamp(end_ts - 1, tz=timezone.utc).date()
    d = start_d
    while d <= end_d:
        yield d
        d = d + timedelta(days=1)


# --------------------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------------------
class CacheSchemaError(ValueError):
    """A DataFrame does not conform to CANONICAL_SCHEMA or violates invariants."""


def _validate_day_frame(df: pl.DataFrame, d: date) -> None:
    """Structural checks before a frame is written to disk. Cheap; called on every write."""
    missing = set(CANONICAL_SCHEMA) - set(df.columns)
    extra = set(df.columns) - set(CANONICAL_SCHEMA)
    if missing or extra:
        raise CacheSchemaError(
            f"column mismatch for {d.isoformat()}: missing={missing} extra={extra}"
        )
    for col, dtype in CANONICAL_SCHEMA.items():
        if df.schema[col] != dtype:
            raise CacheSchemaError(
                f"column {col!r}: expected {dtype}, got {df.schema[col]}"
            )
    if df.is_empty():
        raise CacheSchemaError(f"refusing to write empty frame for {d.isoformat()}")

    # All timestamps must be minute-aligned and fall in the given UTC day.
    day_start = int(datetime(d.year, d.month, d.day, tzinfo=timezone.utc).timestamp())
    day_end = day_start + SECONDS_PER_DAY
    ts = df["ts_open_s"]
    if ts.min() < day_start or ts.max() >= day_end:
        raise CacheSchemaError(
            f"ts_open_s outside day {d.isoformat()}: min={ts.min()} max={ts.max()}"
        )
    if (ts % SECONDS_PER_MINUTE).sum() != 0:
        raise CacheSchemaError(f"ts_open_s not minute-aligned for {d.isoformat()}")
    # OHLCV positivity
    for col in ("open", "high", "low", "close"):
        if (df[col] <= 0).any():
            raise CacheSchemaError(f"non-positive price in {col!r} for {d.isoformat()}")
    if (df["volume"] < 0).any():
        raise CacheSchemaError(f"negative volume for {d.isoformat()}")


# --------------------------------------------------------------------------------------
# Read
# --------------------------------------------------------------------------------------
def read_day(source: Source, d: date) -> pl.DataFrame | None:
    p = day_path(source, d)
    if not p.is_file():
        return None
    return pl.read_parquet(p)


def read_range(source: Source, start_ts: int, end_ts: int) -> pl.DataFrame:
    """Concatenate all cached daily files touching [start_ts, end_ts) and filter.

    Missing days are silently skipped (the caller is expected to have called
    ``ensure_cached`` first). The returned frame is sorted by ``ts_open_s`` and unique
    on that column. Empty frame if no cached day touches the range.
    """
    frames: list[pl.DataFrame] = []
    for d in iter_days(start_ts, end_ts):
        df = read_day(source, d)
        if df is not None:
            frames.append(df)
    if not frames:
        return pl.DataFrame(schema=CANONICAL_SCHEMA)
    out = pl.concat(frames)
    out = out.filter((pl.col("ts_open_s") >= start_ts) & (pl.col("ts_open_s") < end_ts))
    return out.unique(subset=["ts_open_s"]).sort("ts_open_s")


# --------------------------------------------------------------------------------------
# Write
# --------------------------------------------------------------------------------------
def write_day(source: Source, d: date, df: pl.DataFrame) -> Path:
    """Write a day frame atomically: write to a tempfile in the same directory, then
    rename. Prevents half-written files if the process is killed mid-write.

    The frame is validated first (so column-schema errors surface as ``CacheSchemaError``
    rather than a polars ``ColumnNotFoundError``), then normalised (column order, dedup,
    sort), then written.
    """
    _validate_day_frame(df, d)
    df = df.select(list(CANONICAL_SCHEMA.keys())).unique(subset=["ts_open_s"]).sort("ts_open_s")

    out_path = day_path(source, d)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fd, tmp_str = tempfile.mkstemp(
        prefix=f".{d.isoformat()}.", suffix=".parquet.tmp", dir=out_path.parent
    )
    os.close(fd)
    tmp_path = Path(tmp_str)
    try:
        df.write_parquet(tmp_path)
        os.replace(tmp_path, out_path)  # atomic on POSIX when same filesystem
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    logger.info("wrote %d klines for %s %s -> %s", df.height, source, d.isoformat(), out_path)
    return out_path


# --------------------------------------------------------------------------------------
# Coverage diagnostics
# --------------------------------------------------------------------------------------
def missing_days(source: Source, start_ts: int, end_ts: int) -> list[date]:
    return [d for d in iter_days(start_ts, end_ts) if not day_exists(source, d)]


def cached_days(source: Source, start_ts: int, end_ts: int) -> list[date]:
    return [d for d in iter_days(start_ts, end_ts) if day_exists(source, d)]
