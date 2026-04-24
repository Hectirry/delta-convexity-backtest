"""Backtest loop for delta_convexity_v1.

Design
------
One ``TradeRow`` per (window_ts, source). A window is emitted only if BOTH sources
have kline data at each of the three required timestamps (open, T-60, close). When
either source has a gap, the whole window is skipped — Option A from the design brief,
chosen for comparability of the cross-validation tables.

The loop is deliberately explicit (no `backtrader`, no `vectorbt`). Every decision point
is visible in this file.

Output
------
Results are written to ``$BACKTEST_RESULTS_DIR/<run_id>/<source>/trades.parquet`` by the
CLI orchestrator; this module only produces in-memory frames and diagnostic counters.
"""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Iterable

import polars as pl

from delta_convexity.config import (
    ORACLE_RISK_THRESHOLD,
    SHARES_PER_TRADE,
)
from delta_convexity.core import delta as delta_mod
from delta_convexity.core import fees
from delta_convexity.core import pricing
from delta_convexity.core.delta import (
    InvariantError,
    WindowPrices,
    classify_bucket,
    is_oracle_risk,
    side_of,
    validate,
)
from delta_convexity.core.windows import WindowBoundaries, iter_window_boundaries
from delta_convexity.data import cache as cache_mod
from delta_convexity.data.cache import Source

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------------------
# Output schema
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class TradeRow:
    window_ts: int
    source: Source
    open_price: float
    t60_price: float
    close_price: float
    delta: float
    abs_delta: float
    delta_final: float
    bucket_index: int
    bucket_label: str
    side_t60: str               # "UP" | "DOWN" | "FLAT"
    side_final: str             # same universe
    p_implied: float
    hit: bool
    oracle_risk: bool
    fee: float
    pnl_gross: float            # before fees, in USDC for SHARES_PER_TRADE shares
    pnl_net: float              # after fees


TRADE_SCHEMA: dict[str, pl.DataType] = {
    "window_ts": pl.Int64,
    "source": pl.Utf8,
    "open_price": pl.Float64,
    "t60_price": pl.Float64,
    "close_price": pl.Float64,
    "delta": pl.Float64,
    "abs_delta": pl.Float64,
    "delta_final": pl.Float64,
    "bucket_index": pl.Int64,
    "bucket_label": pl.Utf8,
    "side_t60": pl.Utf8,
    "side_final": pl.Utf8,
    "p_implied": pl.Float64,
    "hit": pl.Boolean,
    "oracle_risk": pl.Boolean,
    "fee": pl.Float64,
    "pnl_gross": pl.Float64,
    "pnl_net": pl.Float64,
}


# --------------------------------------------------------------------------------------
# Skip reasons (diagnostic counters)
# --------------------------------------------------------------------------------------
class SkipReason:
    GAP_BINANCE_ONLY = "gap_binance_only"
    GAP_BYBIT_ONLY = "gap_bybit_only"
    GAP_BOTH = "gap_both"
    INVARIANT_BINANCE = "invariant_binance"
    INVARIANT_BYBIT = "invariant_bybit"
    FLAT_T60_BINANCE = "flat_t60_binance"
    FLAT_T60_BYBIT = "flat_t60_bybit"


@dataclass
class BacktestResult:
    trades: pl.DataFrame        # TradeRow per (window_ts, source). 2 rows per valid window.
    n_windows_total: int        # windows in period
    n_windows_used: int         # produced trade rows in BOTH sources
    skip_counts: dict[str, int]

    def total_skipped(self) -> int:
        return sum(self.skip_counts.values())

    def asymmetric_gap_rate(self) -> float:
        if self.n_windows_total == 0:
            return 0.0
        asym = self.skip_counts.get(SkipReason.GAP_BINANCE_ONLY, 0) + self.skip_counts.get(
            SkipReason.GAP_BYBIT_ONLY, 0
        )
        return asym / self.n_windows_total


# --------------------------------------------------------------------------------------
# Lookup helpers
# --------------------------------------------------------------------------------------
def _build_open_price_index(frame: pl.DataFrame) -> dict[int, float]:
    """Map ``ts_open_s -> open`` for fast kline lookup."""
    if frame.is_empty():
        return {}
    return dict(zip(frame["ts_open_s"].to_list(), frame["open"].to_list()))


def _lookup_prices(
    wb: WindowBoundaries,
    idx: dict[int, float],
) -> tuple[float, float, float] | None:
    """Return ``(open, t60, close)`` if all three klines are present, else ``None``."""
    o = idx.get(wb.open_ts)
    t = idx.get(wb.t60_ts)
    c = idx.get(wb.close_ts)
    if o is None or t is None or c is None:
        return None
    return (o, t, c)


# --------------------------------------------------------------------------------------
# Trade row construction
# --------------------------------------------------------------------------------------
def _build_trade_row(wp: WindowPrices) -> TradeRow:
    delta_val = wp.delta()
    abs_delta = abs(delta_val)
    delta_final_val = wp.delta_final()

    bucket = classify_bucket(abs_delta)
    p_implied = pricing.price_winner(abs_delta)

    side_t60_label = side_of(delta_val)
    side_final_label = side_of(delta_final_val)

    # "Apparent T-60 winner" is the side_t60 — we bet on that side at p_implied.
    # A bet wins only when the final side matches the T-60 side (FLAT on either side
    # counts as a non-hit for the purpose of the edge we are measuring).
    hit = side_t60_label == side_final_label and side_t60_label in ("UP", "DOWN")

    fee_usdc = fees.taker_fee(shares=SHARES_PER_TRADE, p=p_implied)
    per_share_payoff = (1.0 - p_implied) if hit else -p_implied
    pnl_gross = SHARES_PER_TRADE * per_share_payoff
    pnl_net = pnl_gross - fee_usdc

    return TradeRow(
        window_ts=wp.window_ts,
        source=wp.source,
        open_price=wp.open_price,
        t60_price=wp.t60_price,
        close_price=wp.close_price,
        delta=delta_val,
        abs_delta=abs_delta,
        delta_final=delta_final_val,
        bucket_index=bucket.index,
        bucket_label=bucket.label,
        side_t60=side_t60_label,
        side_final=side_final_label,
        p_implied=p_implied,
        hit=hit,
        oracle_risk=is_oracle_risk(delta_final_val),
        fee=fee_usdc,
        pnl_gross=pnl_gross,
        pnl_net=pnl_net,
    )


# --------------------------------------------------------------------------------------
# Main loop
# --------------------------------------------------------------------------------------
def run_backtest(
    start_ts: int,
    end_ts: int,
    *,
    binance_klines: pl.DataFrame | None = None,
    bybit_klines: pl.DataFrame | None = None,
) -> BacktestResult:
    """Execute the backtest over ``[start_ts, end_ts)``.

    Both ``binance_klines`` and ``bybit_klines`` must be in canonical cache schema. If
    ``None``, they are loaded from the on-disk cache. Callers responsible for ensuring
    the cache is complete (see ``data.binance_fetcher.ensure_cached_range`` etc.).
    """
    if binance_klines is None:
        binance_klines = cache_mod.read_range("binance", start_ts, end_ts)
    if bybit_klines is None:
        bybit_klines = cache_mod.read_range("bybit", start_ts, end_ts)

    idx_bnc = _build_open_price_index(binance_klines)
    idx_byb = _build_open_price_index(bybit_klines)

    rows: list[TradeRow] = []
    skips: Counter[str] = Counter()
    n_windows_total = 0
    n_windows_used = 0

    for wb in iter_window_boundaries(start_ts, end_ts):
        n_windows_total += 1

        prices_bnc = _lookup_prices(wb, idx_bnc)
        prices_byb = _lookup_prices(wb, idx_byb)

        if prices_bnc is None and prices_byb is None:
            skips[SkipReason.GAP_BOTH] += 1
            continue
        if prices_bnc is None:
            skips[SkipReason.GAP_BINANCE_ONLY] += 1
            continue
        if prices_byb is None:
            skips[SkipReason.GAP_BYBIT_ONLY] += 1
            continue

        wp_bnc = WindowPrices(
            window_ts=wb.open_ts,
            open_price=prices_bnc[0],
            t60_price=prices_bnc[1],
            close_price=prices_bnc[2],
            source="binance",
        )
        wp_byb = WindowPrices(
            window_ts=wb.open_ts,
            open_price=prices_byb[0],
            t60_price=prices_byb[1],
            close_price=prices_byb[2],
            source="bybit",
        )

        try:
            validate(wp_bnc)
        except InvariantError as exc:
            logger.warning("invariant fail binance @ %s: %s", wb.open_ts, exc)
            skips[SkipReason.INVARIANT_BINANCE] += 1
            continue
        try:
            validate(wp_byb)
        except InvariantError as exc:
            logger.warning("invariant fail bybit @ %s: %s", wb.open_ts, exc)
            skips[SkipReason.INVARIANT_BYBIT] += 1
            continue

        # FLAT T-60 means the apparent-winner signal is degenerate; skip (rare).
        if side_of(wp_bnc.delta()) == "FLAT":
            skips[SkipReason.FLAT_T60_BINANCE] += 1
            continue
        if side_of(wp_byb.delta()) == "FLAT":
            skips[SkipReason.FLAT_T60_BYBIT] += 1
            continue

        rows.append(_build_trade_row(wp_bnc))
        rows.append(_build_trade_row(wp_byb))
        n_windows_used += 1

    trades = _rows_to_frame(rows)
    return BacktestResult(
        trades=trades,
        n_windows_total=n_windows_total,
        n_windows_used=n_windows_used,
        skip_counts=dict(skips),
    )


def _rows_to_frame(rows: Iterable[TradeRow]) -> pl.DataFrame:
    records = [asdict(r) for r in rows]
    if not records:
        return pl.DataFrame(schema=TRADE_SCHEMA)
    return pl.DataFrame(records, schema=TRADE_SCHEMA).sort(["source", "window_ts"])
