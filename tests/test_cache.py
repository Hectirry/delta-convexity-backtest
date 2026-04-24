"""Tests for the parquet daily cache."""

from __future__ import annotations

from datetime import date, datetime, timezone
from pathlib import Path

import polars as pl
import pytest

from delta_convexity.data import cache as cache_mod
from delta_convexity.data.cache import (
    CANONICAL_SCHEMA,
    CacheSchemaError,
    EXPECTED_MINUTES_PER_DAY,
    cached_days,
    iter_days,
    missing_days,
    read_day,
    read_range,
    write_day,
)


def _make_day_frame(d: date, n: int = EXPECTED_MINUTES_PER_DAY) -> pl.DataFrame:
    day_start = int(datetime(d.year, d.month, d.day, tzinfo=timezone.utc).timestamp())
    rows = {
        "ts_open_s": [day_start + i * 60 for i in range(n)],
        "open":   [60_000.0 + i * 0.1 for i in range(n)],
        "high":   [60_005.0 + i * 0.1 for i in range(n)],
        "low":    [59_995.0 + i * 0.1 for i in range(n)],
        "close":  [60_001.0 + i * 0.1 for i in range(n)],
        "volume": [10.0 + i * 0.01 for i in range(n)],
    }
    return pl.DataFrame(rows, schema=CANONICAL_SCHEMA)


# --------------------------------------------------------------------------------------
# iter_days
# --------------------------------------------------------------------------------------
class TestIterDays:
    def test_single_day(self) -> None:
        start = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp())
        end = start + 86_400
        assert list(iter_days(start, end)) == [date(2026, 1, 1)]

    def test_multi_day_span(self) -> None:
        start = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp())
        end = int(datetime(2026, 1, 4, tzinfo=timezone.utc).timestamp())
        assert list(iter_days(start, end)) == [
            date(2026, 1, 1), date(2026, 1, 2), date(2026, 1, 3),
        ]

    def test_range_ending_mid_day_includes_that_day(self) -> None:
        start = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp())
        end = int(datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc).timestamp())
        assert list(iter_days(start, end)) == [date(2026, 1, 1)]

    def test_empty_when_end_not_after_start(self) -> None:
        assert list(iter_days(100, 100)) == []
        assert list(iter_days(200, 100)) == []


# --------------------------------------------------------------------------------------
# write / read round-trip
# --------------------------------------------------------------------------------------
class TestWriteAndRead:
    def test_round_trip_preserves_values(self, tmp_path: Path) -> None:
        d = date(2026, 1, 1)
        df = _make_day_frame(d)
        out_path = write_day("binance", d, df)
        assert out_path.is_file()

        read = read_day("binance", d)
        assert read is not None
        assert read.height == df.height
        assert read["ts_open_s"].to_list() == df["ts_open_s"].to_list()
        assert read.schema == df.schema

    def test_read_nonexistent_returns_none(self) -> None:
        assert read_day("binance", date(2026, 1, 1)) is None

    def test_atomic_write_leaves_no_tempfile_on_success(self) -> None:
        d = date(2026, 1, 1)
        df = _make_day_frame(d)
        out_path = write_day("binance", d, df)
        assert not any(p.name.endswith(".tmp") for p in out_path.parent.iterdir())

    def test_sources_do_not_collide(self) -> None:
        d = date(2026, 1, 1)
        write_day("binance", d, _make_day_frame(d))
        write_day("bybit", d, _make_day_frame(d))
        assert read_day("binance", d) is not None
        assert read_day("bybit", d) is not None

    def test_sorted_and_deduplicated_on_write(self) -> None:
        d = date(2026, 1, 1)
        df = _make_day_frame(d, n=10)
        # inject a duplicate row with the same ts_open_s and reverse the order
        duplicated = pl.concat([df, df.head(1)])
        reversed_df = duplicated.reverse()
        write_day("binance", d, reversed_df)

        read = read_day("binance", d)
        assert read is not None
        assert read.height == 10
        ts = read["ts_open_s"].to_list()
        assert ts == sorted(ts)


# --------------------------------------------------------------------------------------
# Write-time validation
# --------------------------------------------------------------------------------------
class TestWriteValidation:
    def test_rejects_missing_columns(self) -> None:
        d = date(2026, 1, 1)
        df = _make_day_frame(d).drop("volume")
        with pytest.raises(CacheSchemaError):
            write_day("binance", d, df)

    def test_rejects_empty_frame(self) -> None:
        d = date(2026, 1, 1)
        df = pl.DataFrame(schema=CANONICAL_SCHEMA)
        with pytest.raises(CacheSchemaError):
            write_day("binance", d, df)

    def test_rejects_timestamp_outside_day(self) -> None:
        d = date(2026, 1, 1)
        df = _make_day_frame(d, n=5)
        # push last ts into the next day
        df = df.with_columns(
            pl.when(pl.col("ts_open_s") == df["ts_open_s"].max())
            .then(pl.col("ts_open_s") + 86_400)
            .otherwise(pl.col("ts_open_s"))
            .alias("ts_open_s")
        )
        with pytest.raises(CacheSchemaError, match="outside day"):
            write_day("binance", d, df)

    def test_rejects_non_minute_aligned_timestamp(self) -> None:
        d = date(2026, 1, 1)
        df = _make_day_frame(d, n=5)
        df = df.with_columns(
            pl.when(pl.col("ts_open_s") == df["ts_open_s"].max())
            .then(pl.col("ts_open_s") + 1)
            .otherwise(pl.col("ts_open_s"))
            .alias("ts_open_s")
        )
        with pytest.raises(CacheSchemaError, match="minute-aligned"):
            write_day("binance", d, df)

    def test_rejects_non_positive_price(self) -> None:
        d = date(2026, 1, 1)
        df = _make_day_frame(d, n=5)
        df = df.with_columns(
            pl.when(pl.col("ts_open_s") == df["ts_open_s"].max())
            .then(pl.lit(0.0))
            .otherwise(pl.col("open"))
            .alias("open")
        )
        with pytest.raises(CacheSchemaError, match="non-positive"):
            write_day("binance", d, df)

    def test_rejects_bad_source(self) -> None:
        d = date(2026, 1, 1)
        with pytest.raises(ValueError):
            write_day("coinbase", d, _make_day_frame(d))  # type: ignore[arg-type]


# --------------------------------------------------------------------------------------
# read_range
# --------------------------------------------------------------------------------------
class TestReadRange:
    def test_concatenates_and_filters(self) -> None:
        d1 = date(2026, 1, 1)
        d2 = date(2026, 1, 2)
        write_day("binance", d1, _make_day_frame(d1))
        write_day("binance", d2, _make_day_frame(d2))

        start = int(datetime(2026, 1, 1, 23, 0, tzinfo=timezone.utc).timestamp())
        end = int(datetime(2026, 1, 2, 1, 0, tzinfo=timezone.utc).timestamp())
        out = read_range("binance", start, end)
        assert out.height == 2 * 60  # last hour of d1 + first hour of d2
        assert out["ts_open_s"].min() >= start
        assert out["ts_open_s"].max() < end

    def test_empty_when_nothing_cached(self) -> None:
        start = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp())
        end = start + 3_600
        out = read_range("binance", start, end)
        assert out.is_empty()
        assert out.schema == CANONICAL_SCHEMA

    def test_deduplicates_across_files(self) -> None:
        d = date(2026, 1, 1)
        write_day("binance", d, _make_day_frame(d, n=60))
        # second write overwrites the file — cache is idempotent per day
        write_day("binance", d, _make_day_frame(d, n=60))
        start = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp())
        end = start + 3_600
        out = read_range("binance", start, end)
        assert out.height == 60


# --------------------------------------------------------------------------------------
# Coverage helpers
# --------------------------------------------------------------------------------------
def test_missing_and_cached_days_split_correctly() -> None:
    d1 = date(2026, 1, 1)
    d2 = date(2026, 1, 2)
    d3 = date(2026, 1, 3)
    write_day("binance", d1, _make_day_frame(d1))
    write_day("binance", d3, _make_day_frame(d3))

    start = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp())
    end = int(datetime(2026, 1, 4, tzinfo=timezone.utc).timestamp())
    assert missing_days("binance", start, end) == [d2]
    assert cached_days("binance", start, end) == [d1, d3]
