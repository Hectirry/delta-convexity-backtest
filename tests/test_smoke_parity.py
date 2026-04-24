"""Cross-source parity smoke test.

Runs against live Binance and Bybit APIs over a short, recent window. Opt-in:

    RUN_NETWORK_TESTS=1 pytest tests/test_smoke_parity.py -v

Rationale: before a full 6-month run, verify that the two fetchers produce klines
whose opening prices agree tightly on the same UTC minute. A systematic divergence
here indicates a fetcher bug (e.g. ms/s confusion, wrong category, reversed ordering)
and must be fixed before the backtest trusts either feed.

Thresholds
----------
- 1m open-price relative diff, median over the sampled day: < 5e-5 (0.005%)
- 1m open-price relative diff, max over the sampled day: < 5e-4 (0.05%)
- Minute-by-minute coverage: at least 95% of minutes present in both sources
- Every shared timestamp is minute-aligned

These are loose enough to tolerate genuine microstructure noise but tight enough to
catch schema or unit-conversion bugs.
"""

from __future__ import annotations

import statistics
from datetime import date, datetime, timedelta, timezone

import pytest
import requests

from delta_convexity.data import binance_fetcher, bybit_fetcher

pytestmark = pytest.mark.network


# Use a recent, complete UTC day. Three days ago is a safe choice: fully finalised,
# no in-progress day, no risk of "today not yet done".
_TODAY = datetime.now(timezone.utc).date()
_SAMPLE_DAY = _TODAY - timedelta(days=3)


@pytest.fixture(scope="module")
def live_day_frames() -> tuple:
    session = requests.Session()
    try:
        bnc = binance_fetcher.fetch_day(_SAMPLE_DAY, session=session)
        byb = bybit_fetcher.fetch_day(_SAMPLE_DAY, session=session)
    finally:
        session.close()
    return _SAMPLE_DAY, bnc, byb


class TestSmokeParity:
    def test_both_sources_return_data(self, live_day_frames) -> None:
        _d, bnc, byb = live_day_frames
        assert bnc.height > 0, "Binance returned no klines"
        assert byb.height > 0, "Bybit returned no klines"

    def test_minute_alignment(self, live_day_frames) -> None:
        _d, bnc, byb = live_day_frames
        for src, df in (("binance", bnc), ("bybit", byb)):
            off = (df["ts_open_s"] % 60).sum()
            assert off == 0, f"{src} has non-minute-aligned timestamps (sum of offsets = {off})"

    def test_coverage_at_least_95_percent(self, live_day_frames) -> None:
        _d, bnc, byb = live_day_frames
        ts_bnc = set(bnc["ts_open_s"].to_list())
        ts_byb = set(byb["ts_open_s"].to_list())
        shared = ts_bnc & ts_byb
        assert len(shared) >= 0.95 * 1440, (
            f"shared minutes {len(shared)} < 95% of 1440 "
            f"(binance={len(ts_bnc)}, bybit={len(ts_byb)})"
        )

    def test_open_price_diff_within_threshold(self, live_day_frames) -> None:
        _d, bnc, byb = live_day_frames
        bnc_map = dict(zip(bnc["ts_open_s"].to_list(), bnc["open"].to_list()))
        byb_map = dict(zip(byb["ts_open_s"].to_list(), byb["open"].to_list()))
        shared_ts = sorted(set(bnc_map) & set(byb_map))
        assert shared_ts, "no shared timestamps between sources"

        rel_diffs = [
            abs(bnc_map[t] - byb_map[t]) / bnc_map[t]
            for t in shared_ts
            if bnc_map[t] > 0
        ]
        median_diff = statistics.median(rel_diffs)
        max_diff = max(rel_diffs)
        assert median_diff < 5e-5, f"median abs rel diff {median_diff:.2e} >= 5e-5"
        assert max_diff < 5e-4, f"max abs rel diff {max_diff:.2e} >= 5e-4"

    def test_sample_day_is_recent_and_complete(self) -> None:
        # Sanity check for the fixture constants themselves — if someone bumps
        # _SAMPLE_DAY to a stale date, the smoke test would silently succeed on cold
        # data. Guard against that.
        assert _SAMPLE_DAY < _TODAY
        assert (_TODAY - _SAMPLE_DAY).days <= 7
        assert isinstance(_SAMPLE_DAY, date)
