"""5-minute window iteration for Polymarket BTC markets.

A window opens at a Unix timestamp divisible by ``WINDOW_SECONDS`` (300). Its open,
T-60 and close kline timestamps are ``ts``, ``ts + 240``, ``ts + 300`` respectively.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

from delta_convexity.config import T_MINUS_60_OFFSET, WINDOW_SECONDS


@dataclass(frozen=True)
class WindowBoundaries:
    open_ts: int
    t60_ts: int
    close_ts: int

    @property
    def required_kline_timestamps(self) -> tuple[int, int, int]:
        """Kline open timestamps that must exist in both sources for this window to be
        included in the backtest. See core/delta.py for the full data contract."""
        return (self.open_ts, self.t60_ts, self.close_ts)


def _first_aligned_ts(start_ts: int) -> int:
    """Smallest ts >= start_ts with ts % WINDOW_SECONDS == 0."""
    rem = start_ts % WINDOW_SECONDS
    return start_ts if rem == 0 else start_ts + (WINDOW_SECONDS - rem)


def iter_window_boundaries(start_ts: int, end_ts: int) -> Iterator[WindowBoundaries]:
    """Yield every 5-minute window whose open and close fall in ``[start_ts, end_ts)``.

    A window is emitted only if ``open_ts + WINDOW_SECONDS <= end_ts``, so the iterator
    does not emit partially-observable windows at the tail. Ordering is chronological.
    """
    if start_ts < 0 or end_ts < 0:
        raise ValueError(f"timestamps must be non-negative: start={start_ts} end={end_ts}")
    if end_ts <= start_ts:
        return

    ts = _first_aligned_ts(start_ts)
    while ts + WINDOW_SECONDS <= end_ts:
        yield WindowBoundaries(
            open_ts=ts,
            t60_ts=ts + T_MINUS_60_OFFSET,
            close_ts=ts + WINDOW_SECONDS,
        )
        ts += WINDOW_SECONDS


def expected_window_count(start_ts: int, end_ts: int) -> int:
    """How many windows ``iter_window_boundaries`` will yield for the given range.

    Useful for progress bars and sanity checks before the full run."""
    if end_ts <= start_ts:
        return 0
    first = _first_aligned_ts(start_ts)
    last_open_allowed = end_ts - WINDOW_SECONDS
    if last_open_allowed < first:
        return 0
    return (last_open_allowed - first) // WINDOW_SECONDS + 1
