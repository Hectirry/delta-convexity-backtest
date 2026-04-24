"""Tests for the Archetapp piecewise pricing model."""

from __future__ import annotations

import pytest

from delta_convexity.core import pricing


class TestBreakpoints:
    """At each breakpoint the piecewise function must be continuous — left and right
    segment endpoints must agree on the function value."""

    @pytest.mark.parametrize(
        "abs_delta,expected",
        [
            (0.0, 0.50),
            (4.9e-5, 0.50),        # still in flat 0.50 region
            (5e-5, 0.50),          # boundary: flat -> linear segment starts at 0.50
            (2e-4, 0.55),          # end of 0.50->0.55 segment
            (5e-4, 0.65),          # end of 0.55->0.65 segment
            (1e-3, 0.80),          # end of 0.65->0.80 segment
            (1.5e-3, 0.92),        # end of 0.80->0.92 segment
        ],
    )
    def test_breakpoint_values(self, abs_delta: float, expected: float) -> None:
        assert pricing.archetapp_piecewise(abs_delta) == pytest.approx(expected, abs=1e-10)

    def test_above_terminal_breakpoint_is_flat_095(self) -> None:
        for d in (1.5e-3 + 1e-9, 2e-3, 5e-3, 1e-2, 0.1):
            assert pricing.archetapp_piecewise(d) == 0.95


class TestLinearInterpolation:
    def test_midpoint_of_0_005_to_0_02_segment(self) -> None:
        # Segment [5e-5, 2e-4] maps 0.50 -> 0.55. Midpoint abs_delta ~= 1.25e-4 -> 0.525.
        mid_abs = (5e-5 + 2e-4) / 2.0
        assert pricing.archetapp_piecewise(mid_abs) == pytest.approx(0.525, abs=1e-9)

    def test_midpoint_of_0_02_to_0_05_segment(self) -> None:
        mid_abs = (2e-4 + 5e-4) / 2.0
        assert pricing.archetapp_piecewise(mid_abs) == pytest.approx(0.60, abs=1e-9)

    def test_midpoint_of_0_05_to_0_10_segment(self) -> None:
        mid_abs = (5e-4 + 1e-3) / 2.0
        assert pricing.archetapp_piecewise(mid_abs) == pytest.approx(0.725, abs=1e-9)


class TestMonotonicity:
    def test_price_non_decreasing_in_abs_delta(self) -> None:
        grid = [0.0, 1e-6, 1e-5, 5e-5, 1e-4, 2e-4, 3e-4, 5e-4, 8e-4, 1e-3, 1.5e-3, 2e-3, 5e-3]
        prices = [pricing.archetapp_piecewise(x) for x in grid]
        for earlier, later in zip(prices, prices[1:]):
            assert later >= earlier, f"non-monotone at {earlier} -> {later}"

    def test_price_bounded_between_0_5_and_0_95(self) -> None:
        for d in (0.0, 1e-5, 1e-4, 5e-4, 1e-3, 2e-3, 1.0):
            p = pricing.archetapp_piecewise(d)
            assert 0.5 <= p <= 0.95


class TestInputValidation:
    def test_rejects_negative(self) -> None:
        with pytest.raises(ValueError):
            pricing.archetapp_piecewise(-1e-9)

    def test_rejects_nan(self) -> None:
        with pytest.raises(ValueError):
            pricing.archetapp_piecewise(float("nan"))


class TestModelSwap:
    def test_price_winner_uses_active_model(self) -> None:
        pricing.reset_pricing_model()
        assert pricing.price_winner(3e-4) == pricing.archetapp_piecewise(3e-4)

        pricing.set_pricing_model(lambda _d: 0.77)
        try:
            assert pricing.price_winner(3e-4) == 0.77
            assert pricing.price_winner(0.0) == 0.77
        finally:
            pricing.reset_pricing_model()

    def test_registry_contains_default(self) -> None:
        assert "archetapp_piecewise" in pricing.AVAILABLE_MODELS
