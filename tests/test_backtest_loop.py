"""Tests for the backtest loop — synthetic data, no network."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Iterable

import polars as pl
import pytest

from delta_convexity.config import SHARES_PER_TRADE
from delta_convexity.core import backtest as bt
from delta_convexity.core import fees, pricing
from delta_convexity.core.backtest import SkipReason, run_backtest
from delta_convexity.data.cache import CANONICAL_SCHEMA


def _kline_frame(rows: Iterable[tuple[int, float, float]]) -> pl.DataFrame:
    """Build a canonical-schema frame from (ts_open_s, open, close) tuples.

    high/low/volume are filled with sensible placeholders since the backtest only
    reads the open price.
    """
    ts = []
    opens = []
    highs = []
    lows = []
    closes = []
    vols = []
    for t, o, c in rows:
        ts.append(int(t))
        opens.append(float(o))
        highs.append(float(max(o, c)))
        lows.append(float(min(o, c)))
        closes.append(float(c))
        vols.append(1.0)
    return pl.DataFrame(
        {
            "ts_open_s": ts,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": vols,
        },
        schema=CANONICAL_SCHEMA,
    )


# --------------------------------------------------------------------------------------
# Smallest happy path
# --------------------------------------------------------------------------------------
class TestHappyPath:
    def test_single_window_produces_two_rows(self) -> None:
        start = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp())
        end = start + 300

        # Binance: up-then-up (winner UP, hit)
        bnc = _kline_frame([
            (start, 60_000.0, 60_000.0),
            (start + 60, 60_000.0, 60_000.0),
            (start + 120, 60_000.0, 60_000.0),
            (start + 180, 60_000.0, 60_000.0),
            (start + 240, 60_003.0, 60_003.0),   # t60 -> 60_003
            (start + 300, 60_005.0, 60_005.0),   # close -> 60_005
        ])
        # Bybit: up-then-down (apparent UP, actual DOWN, miss)
        byb = _kline_frame([
            (start, 60_000.0, 60_000.0),
            (start + 60, 60_000.0, 60_000.0),
            (start + 120, 60_000.0, 60_000.0),
            (start + 180, 60_000.0, 60_000.0),
            (start + 240, 60_003.0, 60_003.0),
            (start + 300, 59_995.0, 59_995.0),
        ])

        result = run_backtest(start, end, binance_klines=bnc, bybit_klines=byb)
        assert result.n_windows_total == 1
        assert result.n_windows_used == 1
        assert result.trades.height == 2
        assert result.skip_counts == {}

        rows = result.trades.sort("source")
        row_bnc = rows.row(0, named=True)
        row_byb = rows.row(1, named=True)
        assert row_bnc["source"] == "binance"
        assert row_byb["source"] == "bybit"

        assert row_bnc["side_t60"] == "UP"
        assert row_bnc["side_final"] == "UP"
        assert row_bnc["hit"] is True
        assert row_byb["side_t60"] == "UP"
        assert row_byb["side_final"] == "DOWN"
        assert row_byb["hit"] is False

    def test_pnl_accounting_is_correct(self) -> None:
        start = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp())
        end = start + 300
        # Delta = (60_003 - 60_000)/60_000 = 5e-5 → piecewise linear seg [5e-5, 2e-4]
        # at lo edge → price_winner = 0.50
        bnc = _kline_frame([
            (start, 60_000.0, 60_000.0),
            (start + 60, 60_000.0, 60_000.0),
            (start + 120, 60_000.0, 60_000.0),
            (start + 180, 60_000.0, 60_000.0),
            (start + 240, 60_003.0, 60_003.0),   # delta=5e-5
            (start + 300, 60_005.0, 60_005.0),   # wins
        ])
        byb = bnc.clone()

        result = run_backtest(start, end, binance_klines=bnc, bybit_klines=byb)
        row = result.trades.sort("source").row(0, named=True)
        expected_p = pricing.archetapp_piecewise(5e-5)
        assert row["p_implied"] == pytest.approx(expected_p)
        expected_fee = fees.taker_fee(SHARES_PER_TRADE, expected_p)
        assert row["fee"] == pytest.approx(expected_fee)
        expected_gross = SHARES_PER_TRADE * (1.0 - expected_p)  # hit
        assert row["pnl_gross"] == pytest.approx(expected_gross)
        assert row["pnl_net"] == pytest.approx(expected_gross - expected_fee)

    def test_loss_pnl_is_negative_of_price(self) -> None:
        start = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp())
        end = start + 300
        bnc = _kline_frame([
            (start, 60_000.0, 60_000.0),
            (start + 60, 60_000.0, 60_000.0),
            (start + 120, 60_000.0, 60_000.0),
            (start + 180, 60_000.0, 60_000.0),
            (start + 240, 60_003.0, 60_003.0),
            (start + 300, 59_997.0, 59_997.0),  # delta_final < 0 → miss
        ])
        byb = bnc.clone()

        result = run_backtest(start, end, binance_klines=bnc, bybit_klines=byb)
        row = result.trades.sort("source").row(0, named=True)
        expected_p = pricing.archetapp_piecewise(5e-5)
        assert row["hit"] is False
        assert row["pnl_gross"] == pytest.approx(-SHARES_PER_TRADE * expected_p)


# --------------------------------------------------------------------------------------
# Skip accounting
# --------------------------------------------------------------------------------------
class TestGapAccounting:
    def test_asymmetric_gap_skips_window_and_counts(self) -> None:
        start = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp())
        end = start + 300

        bnc = _kline_frame([
            (start, 60_000.0, 60_000.0),
            (start + 240, 60_003.0, 60_003.0),
            (start + 300, 60_005.0, 60_005.0),
        ])
        byb = _kline_frame([
            (start, 60_000.0, 60_000.0),
            # missing t60
            (start + 300, 60_005.0, 60_005.0),
        ])

        result = run_backtest(start, end, binance_klines=bnc, bybit_klines=byb)
        assert result.n_windows_total == 1
        assert result.n_windows_used == 0
        assert result.skip_counts[SkipReason.GAP_BYBIT_ONLY] == 1
        assert result.trades.height == 0
        assert result.asymmetric_gap_rate() == pytest.approx(1.0)

    def test_both_gaps_classified_as_gap_both(self) -> None:
        start = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp())
        end = start + 300
        empty = _kline_frame([])
        result = run_backtest(start, end, binance_klines=empty, bybit_klines=empty)
        assert result.skip_counts == {SkipReason.GAP_BOTH: 1}


class TestFlatT60:
    def test_flat_window_is_skipped(self) -> None:
        start = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp())
        end = start + 300
        bnc = _kline_frame([
            (start, 60_000.0, 60_000.0),
            (start + 240, 60_000.0, 60_000.0),  # flat delta at t60
            (start + 300, 60_005.0, 60_005.0),
        ])
        byb = bnc.clone()
        result = run_backtest(start, end, binance_klines=bnc, bybit_klines=byb)
        assert result.n_windows_used == 0
        assert result.skip_counts[SkipReason.FLAT_T60_BINANCE] == 1


class TestInvariantFailure:
    def test_absurd_delta_skipped_and_counted(self) -> None:
        start = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp())
        end = start + 300
        # 99% jump in 4 minutes — obvious corrupted feed
        bad = _kline_frame([
            (start, 60_000.0, 60_000.0),
            (start + 240, 120_000.0, 120_000.0),
            (start + 300, 60_000.0, 60_000.0),
        ])
        good = _kline_frame([
            (start, 60_000.0, 60_000.0),
            (start + 240, 60_003.0, 60_003.0),
            (start + 300, 60_005.0, 60_005.0),
        ])
        result = run_backtest(start, end, binance_klines=bad, bybit_klines=good)
        assert result.n_windows_used == 0
        assert result.skip_counts[SkipReason.INVARIANT_BINANCE] == 1


# --------------------------------------------------------------------------------------
# Multi-window determinism
# --------------------------------------------------------------------------------------
class TestDeterminism:
    def test_multiple_windows_produce_chronological_output(self) -> None:
        start = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp())
        end = start + 3 * 300

        kline_times = [start + 60 * i for i in range(16)]
        bnc = _kline_frame(
            [(t, 60_000.0 + i * 0.5, 60_000.0 + i * 0.5) for i, t in enumerate(kline_times)]
        )
        byb = bnc.clone()

        result = run_backtest(start, end, binance_klines=bnc, bybit_klines=byb)
        assert result.n_windows_used == 3
        assert result.trades.height == 6

        ts_by_source = {
            src: result.trades.filter(pl.col("source") == src)["window_ts"].to_list()
            for src in ("binance", "bybit")
        }
        for src, ts_list in ts_by_source.items():
            assert ts_list == sorted(ts_list), f"{src} output not chronological"

    def test_two_runs_with_same_input_produce_equal_frames(self) -> None:
        start = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp())
        end = start + 300
        bnc = _kline_frame([
            (start, 60_000.0, 60_000.0),
            (start + 240, 60_003.0, 60_003.0),
            (start + 300, 60_005.0, 60_005.0),
        ])
        byb = bnc.clone()
        r1 = run_backtest(start, end, binance_klines=bnc, bybit_klines=byb)
        r2 = run_backtest(start, end, binance_klines=bnc, bybit_klines=byb)
        assert r1.trades.equals(r2.trades)
        assert r1.skip_counts == r2.skip_counts


def test_trade_schema_matches_module_constant() -> None:
    start = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp())
    end = start + 300
    bnc = _kline_frame([
        (start, 60_000.0, 60_000.0),
        (start + 240, 60_003.0, 60_003.0),
        (start + 300, 60_005.0, 60_005.0),
    ])
    byb = bnc.clone()
    result = run_backtest(start, end, binance_klines=bnc, bybit_klines=byb)
    assert result.trades.schema == bt.TRADE_SCHEMA
