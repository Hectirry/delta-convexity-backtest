"""Tests for the WindowPrices data contract + bucket classification."""

from __future__ import annotations

import math

import pytest

from delta_convexity.config import (
    ABS_DELTA_BUCKETS_FRACTIONAL,
    MAX_ABS_DELTA_ALLOWED,
    ORACLE_RISK_THRESHOLD,
)
from delta_convexity.core import delta as delta_mod
from delta_convexity.core.delta import InvariantError, WindowPrices


def _wp(
    window_ts: int = 1_800_000_000,
    open_price: float = 60_000.0,
    t60_price: float = 60_003.0,
    close_price: float = 60_004.0,
    source: str = "binance",
) -> WindowPrices:
    return WindowPrices(
        window_ts=window_ts,
        open_price=open_price,
        t60_price=t60_price,
        close_price=close_price,
        source=source,  # type: ignore[arg-type]
    )


class TestValidateAccepts:
    def test_basic_valid_window(self) -> None:
        delta_mod.validate(_wp())

    def test_bybit_source_ok(self) -> None:
        delta_mod.validate(_wp(source="bybit"))

    def test_small_negative_delta_ok(self) -> None:
        wp = _wp(t60_price=59_998.0, close_price=59_997.5)
        delta_mod.validate(wp)


class TestValidateRejects:
    def test_rejects_unaligned_window_ts(self) -> None:
        wp = _wp(window_ts=1_800_000_001)
        with pytest.raises(InvariantError, match="not aligned"):
            delta_mod.validate(wp)

    def test_rejects_negative_window_ts(self) -> None:
        wp = _wp(window_ts=-300)
        with pytest.raises(InvariantError):
            delta_mod.validate(wp)

    @pytest.mark.parametrize("bad_price", [0.0, -1.0, float("nan"), float("inf"), -float("inf")])
    def test_rejects_non_positive_or_non_finite_prices(self, bad_price: float) -> None:
        with pytest.raises(InvariantError):
            delta_mod.validate(_wp(open_price=bad_price))
        with pytest.raises(InvariantError):
            delta_mod.validate(_wp(t60_price=bad_price))
        with pytest.raises(InvariantError):
            delta_mod.validate(_wp(close_price=bad_price))

    def test_rejects_absurd_delta(self) -> None:
        # > 50% jump in 4 minutes -> corrupted feed
        wp = _wp(open_price=60_000.0, t60_price=100_000.0, close_price=100_000.0)
        with pytest.raises(InvariantError, match="corrupted data"):
            delta_mod.validate(wp)

    def test_rejects_absurd_final_delta(self) -> None:
        wp = _wp(open_price=60_000.0, t60_price=60_001.0, close_price=200_000.0)
        with pytest.raises(InvariantError, match="corrupted data"):
            delta_mod.validate(wp)

    def test_rejects_unknown_source(self) -> None:
        wp = WindowPrices(
            window_ts=1_800_000_000,
            open_price=60_000.0,
            t60_price=60_001.0,
            close_price=60_002.0,
            source="coinbase",  # type: ignore[arg-type]
        )
        with pytest.raises(InvariantError, match="source"):
            delta_mod.validate(wp)


class TestDeltaProperties:
    def test_delta_sign_positive_on_t60_increase(self) -> None:
        wp = _wp(open_price=60_000.0, t60_price=60_060.0)
        assert wp.delta() > 0

    def test_delta_sign_negative_on_t60_decrease(self) -> None:
        wp = _wp(open_price=60_000.0, t60_price=59_940.0)
        assert wp.delta() < 0

    def test_delta_final_uses_close_price(self) -> None:
        wp = _wp(open_price=60_000.0, t60_price=60_001.0, close_price=60_060.0)
        assert wp.delta_final() == pytest.approx(60.0 / 60_000.0)


class TestClassifyBucket:
    def test_matches_every_bucket(self) -> None:
        # Midpoint of each bucket falls inside that bucket.
        for i, (lo, hi) in enumerate(ABS_DELTA_BUCKETS_FRACTIONAL):
            if math.isinf(hi):
                probe = lo + 1e-3
            else:
                probe = (lo + hi) / 2.0
            b = delta_mod.classify_bucket(probe)
            assert b.index == i

    def test_left_edge_belongs_to_bucket(self) -> None:
        # Buckets are half-open [lo, hi) — the lo edge belongs to the current bucket.
        for i, (lo, _hi) in enumerate(ABS_DELTA_BUCKETS_FRACTIONAL):
            assert delta_mod.classify_bucket(lo).index == i

    def test_right_edge_belongs_to_next_bucket(self) -> None:
        for i, (_lo, hi) in enumerate(ABS_DELTA_BUCKETS_FRACTIONAL[:-1]):
            assert delta_mod.classify_bucket(hi).index == i + 1

    def test_huge_value_falls_in_terminal_bucket(self) -> None:
        last_idx = len(ABS_DELTA_BUCKETS_FRACTIONAL) - 1
        assert delta_mod.classify_bucket(0.49).index == last_idx

    def test_rejects_negative(self) -> None:
        with pytest.raises(ValueError):
            delta_mod.classify_bucket(-1e-9)

    def test_rejects_nan(self) -> None:
        with pytest.raises(ValueError):
            delta_mod.classify_bucket(float("nan"))


class TestSideAndOracleRisk:
    def test_side_up_down_flat(self) -> None:
        assert delta_mod.side_of(1e-4) == "UP"
        assert delta_mod.side_of(-1e-4) == "DOWN"
        assert delta_mod.side_of(0.0) == "FLAT"

    def test_oracle_risk_threshold(self) -> None:
        assert delta_mod.is_oracle_risk(0.0) is True
        assert delta_mod.is_oracle_risk(ORACLE_RISK_THRESHOLD - 1e-9) is True
        assert delta_mod.is_oracle_risk(ORACLE_RISK_THRESHOLD) is False
        assert delta_mod.is_oracle_risk(-ORACLE_RISK_THRESHOLD) is False


def test_max_abs_delta_allowed_is_sane() -> None:
    # Paranoia: if someone ever edits this constant below the buckets' reach, the
    # backtest would silently drop plausible outcomes. Guard against it.
    assert MAX_ABS_DELTA_ALLOWED > 1.5e-3
