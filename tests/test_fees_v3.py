"""Tests for the Polymarket V3 fee model (crypto category).

Network-dependent tests (docs verification) are marked and can be deselected with
``pytest -m "not network"``.
"""

from __future__ import annotations

import math

import pytest

from delta_convexity.core import fees


# --------------------------------------------------------------------------------------
# Structural properties — these must hold regardless of the exact max rate.
# --------------------------------------------------------------------------------------
class TestFeeRateStructure:
    def test_peak_at_p_equals_half(self) -> None:
        assert fees.fee_rate_v3(0.5) == pytest.approx(fees.MAX_FEE_RATE)

    def test_zero_at_boundaries(self) -> None:
        assert fees.fee_rate_v3(0.0) == pytest.approx(0.0, abs=1e-12)
        assert fees.fee_rate_v3(1.0) == pytest.approx(0.0, abs=1e-12)

    def test_symmetric_around_half(self) -> None:
        for d in (0.05, 0.15, 0.30, 0.49):
            assert fees.fee_rate_v3(0.5 - d) == pytest.approx(fees.fee_rate_v3(0.5 + d))

    def test_monotone_decay_from_center(self) -> None:
        prices = [0.50, 0.55, 0.65, 0.80, 0.95]
        rates = [fees.fee_rate_v3(p) for p in prices]
        for earlier, later in zip(rates, rates[1:]):
            assert later < earlier

    def test_non_negative_over_unit_interval(self) -> None:
        for p in (0.0, 0.01, 0.25, 0.5, 0.75, 0.99, 1.0):
            assert fees.fee_rate_v3(p) >= 0.0

    def test_rejects_out_of_range(self) -> None:
        for bad in (-0.01, 1.01, -1e-9, 1 + 1e-9):
            with pytest.raises(ValueError):
                fees.fee_rate_v3(bad)


# --------------------------------------------------------------------------------------
# Exact numeric cases — the hardcoded constants anchor these. If V3 docs change the
# schedule, these values update (and so must the docs verifier).
# --------------------------------------------------------------------------------------
class TestFeeRateCanonical:
    def test_at_center(self) -> None:
        assert fees.fee_rate_v3(0.5) == pytest.approx(0.018)

    def test_at_p_055(self) -> None:
        # fee_rate(0.55) = 0.018 * (1 - 2*0.05) = 0.018 * 0.9 = 0.0162
        assert fees.fee_rate_v3(0.55) == pytest.approx(0.0162)

    def test_at_p_065(self) -> None:
        # fee_rate(0.65) = 0.018 * (1 - 2*0.15) = 0.018 * 0.7 = 0.0126
        assert fees.fee_rate_v3(0.65) == pytest.approx(0.0126)

    def test_at_p_080(self) -> None:
        # fee_rate(0.80) = 0.018 * (1 - 2*0.3) = 0.018 * 0.4 = 0.0072
        assert fees.fee_rate_v3(0.80) == pytest.approx(0.0072)

    def test_at_p_095(self) -> None:
        # fee_rate(0.95) = 0.018 * (1 - 2*0.45) = 0.018 * 0.1 = 0.0018
        assert fees.fee_rate_v3(0.95) == pytest.approx(0.0018)


# --------------------------------------------------------------------------------------
# Taker fee and maker rebate
# --------------------------------------------------------------------------------------
class TestTakerFee:
    def test_five_shares_at_center(self) -> None:
        # 5 shares * 0.018 = 0.09 USDC
        assert fees.taker_fee(shares=5, p=0.5) == pytest.approx(0.09)

    def test_zero_shares_is_zero(self) -> None:
        assert fees.taker_fee(shares=0, p=0.5) == 0.0

    def test_rejects_negative_shares(self) -> None:
        with pytest.raises(ValueError):
            fees.taker_fee(shares=-1, p=0.5)

    def test_linear_in_shares(self) -> None:
        base = fees.taker_fee(shares=1, p=0.65)
        for n in (2, 5, 100):
            assert fees.taker_fee(shares=n, p=0.65) == pytest.approx(n * base)


class TestMakerRebate:
    def test_is_twenty_percent_of_taker(self) -> None:
        # Crypto category only — other categories use 25%. This test guards the
        # category-specific constant from silently regressing.
        for p in (0.55, 0.65, 0.80):
            rebate = fees.maker_rebate(shares=10, p=p)
            taker = fees.taker_fee(shares=10, p=p)
            assert rebate == pytest.approx(0.20 * taker)

    def test_constant_value(self) -> None:
        assert fees.MAKER_REBATE_FRACTION == pytest.approx(0.20)


# --------------------------------------------------------------------------------------
# Docs verification parser (no network; hand-built samples).
# --------------------------------------------------------------------------------------
class TestExtractCryptoMaxFee:
    def test_finds_one_point_eight_percent(self) -> None:
        text = "... Polymarket fees: Crypto category max 1.80% at p=0.50 ..."
        assert fees._extract_crypto_max_fee(text) == pytest.approx(0.018)

    def test_finds_one_point_eight_no_trailing_zero(self) -> None:
        text = "Crypto: 1.8%"
        assert fees._extract_crypto_max_fee(text) == pytest.approx(0.018)

    def test_returns_none_without_crypto_keyword(self) -> None:
        text = "Sports: 2.00%  Politics: 1.50%"
        assert fees._extract_crypto_max_fee(text) is None


# --------------------------------------------------------------------------------------
# Summary payload stability
# --------------------------------------------------------------------------------------
def test_fee_model_summary_shape() -> None:
    summary = fees.fee_model_summary()
    assert summary["version"] == "V3"
    assert summary["category"] == "crypto"
    assert summary["max_fee_rate"] == pytest.approx(0.018)
    assert summary["maker_rebate_fraction"] == pytest.approx(0.20)
    assert summary["docs_url"].startswith("https://")
    assert math.isclose(summary["max_fee_rate"], fees.MAX_FEE_RATE)
