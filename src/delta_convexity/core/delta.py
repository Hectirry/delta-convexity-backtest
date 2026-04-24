"""Data contracts for window prices and delta classification.

A single ``WindowPrices`` instance represents one observation of a 5-minute Polymarket
window from one source (Binance or Bybit). Instances must pass ``validate()`` before
they enter the backtest. Invariant failures are logged with structured detail and the
window is skipped — never silently.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from delta_convexity.config import (
    ABS_DELTA_BUCKETS_FRACTIONAL,
    MAX_ABS_DELTA_ALLOWED,
    ORACLE_RISK_THRESHOLD,
    T_MINUS_60_OFFSET,
    WINDOW_SECONDS,
)

Source = Literal["binance", "bybit"]


class InvariantError(ValueError):
    """A WindowPrices instance failed one of the non-negotiable invariants."""


@dataclass(frozen=True)
class WindowPrices:
    window_ts: int        # Unix seconds, window open; must be divisible by WINDOW_SECONDS
    open_price: float     # BTC price at window_ts
    t60_price: float      # BTC price at window_ts + T_MINUS_60_OFFSET (i.e. 60s before close)
    close_price: float    # BTC price at window_ts + WINDOW_SECONDS (i.e. window close)
    source: Source

    def delta(self) -> float:
        return (self.t60_price - self.open_price) / self.open_price

    def delta_final(self) -> float:
        return (self.close_price - self.open_price) / self.open_price


@dataclass(frozen=True)
class BucketAssignment:
    index: int
    lo: float
    hi: float
    label: str  # human-readable; see _format_label


def _format_label(lo: float, hi: float) -> str:
    lo_s = f"{lo * 100:.4f}%"
    hi_s = "inf" if math.isinf(hi) else f"{hi * 100:.4f}%"
    return f"[{lo_s}, {hi_s})"


_BUCKETS_WITH_LABELS: tuple[BucketAssignment, ...] = tuple(
    BucketAssignment(index=i, lo=lo, hi=hi, label=_format_label(lo, hi))
    for i, (lo, hi) in enumerate(ABS_DELTA_BUCKETS_FRACTIONAL)
)


def validate(wp: WindowPrices) -> None:
    """Enforce the non-negotiable data contracts. Raise ``InvariantError`` on any violation.

    Callers (the backtest loop) catch this, log the structured error with the window_ts
    and source, increment the skip counter, and continue. Never silently skip."""
    if wp.window_ts < 0:
        raise InvariantError(f"window_ts={wp.window_ts} must be non-negative")
    if wp.window_ts % WINDOW_SECONDS != 0:
        raise InvariantError(
            f"window_ts={wp.window_ts} not aligned to {WINDOW_SECONDS}s boundary "
            f"(remainder={wp.window_ts % WINDOW_SECONDS})"
        )
    for name, val in (
        ("open_price", wp.open_price),
        ("t60_price", wp.t60_price),
        ("close_price", wp.close_price),
    ):
        if not math.isfinite(val):
            raise InvariantError(f"{name}={val!r} is not finite")
        if val <= 0:
            raise InvariantError(f"{name}={val!r} must be > 0")

    delta = wp.delta()
    if not math.isfinite(delta) or abs(delta) >= MAX_ABS_DELTA_ALLOWED:
        raise InvariantError(
            f"|delta|={abs(delta):.6f} >= {MAX_ABS_DELTA_ALLOWED} "
            f"— corrupted data (window_ts={wp.window_ts}, source={wp.source})"
        )

    delta_final = wp.delta_final()
    if not math.isfinite(delta_final) or abs(delta_final) >= MAX_ABS_DELTA_ALLOWED:
        raise InvariantError(
            f"|delta_final|={abs(delta_final):.6f} >= {MAX_ABS_DELTA_ALLOWED} "
            f"— corrupted data (window_ts={wp.window_ts}, source={wp.source})"
        )

    if wp.source not in ("binance", "bybit"):
        raise InvariantError(f"source={wp.source!r} must be 'binance' or 'bybit'")


def classify_bucket(abs_delta: float) -> BucketAssignment:
    """Return the bucket assignment for a non-negative absolute delta (fractional).

    Buckets are half-open ``[lo, hi)``. The terminal bucket has ``hi = +inf``.
    """
    if abs_delta != abs_delta or abs_delta < 0:
        raise ValueError(f"abs_delta must be a non-negative finite value, got {abs_delta!r}")
    for b in _BUCKETS_WITH_LABELS:
        if abs_delta < b.hi:
            return b
    # Unreachable — last bucket has hi = +inf — but retained as defensive guarantee.
    raise RuntimeError(f"No bucket matched abs_delta={abs_delta!r}")


def bucket_count() -> int:
    return len(_BUCKETS_WITH_LABELS)


def all_buckets() -> tuple[BucketAssignment, ...]:
    return _BUCKETS_WITH_LABELS


def side_of(delta_value: float) -> Literal["UP", "DOWN", "FLAT"]:
    """Direction of the delta. FLAT only for exactly zero — T-60 with delta == 0 is
    degenerate and the window contributes no apparent-winner signal."""
    if delta_value > 0:
        return "UP"
    if delta_value < 0:
        return "DOWN"
    return "FLAT"


def is_oracle_risk(delta_final_value: float) -> bool:
    """Flag windows with ``|delta_final| < ORACLE_RISK_THRESHOLD``. These are candidates
    for Chainlink-vs-Binance/Bybit oracle divergence and get reported separately."""
    return abs(delta_final_value) < ORACLE_RISK_THRESHOLD


# Re-exported constants for tests and callers.
__all__ = [
    "BucketAssignment",
    "InvariantError",
    "Source",
    "T_MINUS_60_OFFSET",
    "WINDOW_SECONDS",
    "WindowPrices",
    "all_buckets",
    "bucket_count",
    "classify_bucket",
    "is_oracle_risk",
    "side_of",
    "validate",
]
