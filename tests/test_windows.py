"""Tests for 5-minute window iteration."""

from __future__ import annotations

import pytest

from delta_convexity.config import (
    PERIOD_END_TS,
    PERIOD_START_TS,
    T_MINUS_60_OFFSET,
    WINDOW_SECONDS,
)
from delta_convexity.core.windows import (
    WindowBoundaries,
    expected_window_count,
    iter_window_boundaries,
)


class TestBoundaries:
    def test_t60_and_close_offsets_are_correct(self) -> None:
        [w] = list(iter_window_boundaries(300, 600))
        assert w.open_ts == 300
        assert w.t60_ts == 300 + T_MINUS_60_OFFSET
        assert w.close_ts == 300 + WINDOW_SECONDS

    def test_yields_aligned_open_timestamps(self) -> None:
        # unaligned start -> first emitted open is next 300-second boundary
        windows = list(iter_window_boundaries(301, 2_000))
        for w in windows:
            assert w.open_ts % WINDOW_SECONDS == 0

    def test_first_window_begins_at_aligned_ts(self) -> None:
        windows = list(iter_window_boundaries(301, 2_000))
        assert windows[0].open_ts == 600

    def test_already_aligned_start_is_first_window(self) -> None:
        windows = list(iter_window_boundaries(600, 2_000))
        assert windows[0].open_ts == 600

    def test_does_not_emit_partial_trailing_window(self) -> None:
        # A window whose close would exceed end_ts must not be emitted.
        windows = list(iter_window_boundaries(0, 299))  # window [0, 300) does not fit
        assert windows == []

        windows = list(iter_window_boundaries(0, 300))  # exactly one window [0, 300)
        assert len(windows) == 1
        assert windows[0].open_ts == 0
        assert windows[0].close_ts == 300

        # [0, 599) fits exactly one window ([0, 300)); the next ([300, 600)) exceeds end.
        windows = list(iter_window_boundaries(0, 599))
        assert len(windows) == 1
        assert windows[0].close_ts == 300

    def test_chronological_order(self) -> None:
        windows = list(iter_window_boundaries(0, 3_600))
        opens = [w.open_ts for w in windows]
        assert opens == sorted(opens)
        assert all(b - a == WINDOW_SECONDS for a, b in zip(opens, opens[1:]))

    def test_required_kline_timestamps_tuple(self) -> None:
        w = WindowBoundaries(open_ts=600, t60_ts=840, close_ts=900)
        assert w.required_kline_timestamps == (600, 840, 900)


class TestEmpty:
    def test_empty_when_end_before_start(self) -> None:
        assert list(iter_window_boundaries(1_000, 500)) == []

    def test_empty_when_end_equals_start(self) -> None:
        assert list(iter_window_boundaries(1_000, 1_000)) == []

    def test_rejects_negative_timestamps(self) -> None:
        with pytest.raises(ValueError):
            list(iter_window_boundaries(-1, 100))
        with pytest.raises(ValueError):
            list(iter_window_boundaries(0, -1))


class TestExpectedWindowCount:
    def test_matches_iterator_length(self) -> None:
        for start, end in [
            (0, 300),
            (0, 301),
            (0, 900),
            (301, 2_000),
            (1_800_000_000, 1_800_060_000),
        ]:
            n_expected = expected_window_count(start, end)
            n_actual = sum(1 for _ in iter_window_boundaries(start, end))
            assert n_expected == n_actual, f"mismatch for [{start}, {end})"

    def test_zero_for_empty_range(self) -> None:
        assert expected_window_count(100, 50) == 0
        assert expected_window_count(100, 100) == 0
        assert expected_window_count(0, 299) == 0


class TestConfigPeriod:
    def test_configured_period_yields_expected_approximate_count(self) -> None:
        # 6 months * ~30.4 days/month * 24h * 60m / 5m/window ~= 52_480 windows.
        # Exact count depends on month lengths in the UTC period.
        n = expected_window_count(PERIOD_START_TS, PERIOD_END_TS)
        assert 50_000 < n < 54_000

    def test_every_configured_window_is_well_formed(self) -> None:
        sampled = []
        for i, w in enumerate(iter_window_boundaries(PERIOD_START_TS, PERIOD_END_TS)):
            if i % 5_000 == 0:
                sampled.append(w)
            if i > 60_000:  # guard against pathological runaway
                pytest.fail("iterator produced more than 60k windows in 6 months")
        assert sampled, "iterator yielded no windows over configured period"
        for w in sampled:
            assert w.open_ts % WINDOW_SECONDS == 0
            assert w.close_ts - w.open_ts == WINDOW_SECONDS
            assert w.t60_ts - w.open_ts == T_MINUS_60_OFFSET
