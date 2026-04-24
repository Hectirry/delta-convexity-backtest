"""Token pricing model for Polymarket BTC 5m binary markets.

The Archetapp piecewise model maps the absolute return ``|delta|`` (observed at T-60s)
to an implied token price for the apparent winning side. The interface is intentionally
narrow — a single callable ``price_winner(|delta|) -> float`` — so an alternative model
(fitted from real order-book data) can be swapped in without touching the backtest loop.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol


class PricingModel(Protocol):
    def __call__(self, abs_delta: float) -> float: ...


# Breakpoints expressed as fractional returns (not percents).
# 0.005% == 5e-5;  0.02% == 2e-4;  0.05% == 5e-4;  0.10% == 1e-3;  0.15% == 1.5e-3.
@dataclass(frozen=True)
class _Segment:
    abs_delta_lo: float
    abs_delta_hi: float
    price_lo: float
    price_hi: float


_ARCHETAPP_SEGMENTS: tuple[_Segment, ...] = (
    _Segment(0.0, 5e-5, 0.50, 0.50),      # flat 0.50 below 0.005%
    _Segment(5e-5, 2e-4, 0.50, 0.55),     # 0.005% -> 0.02%
    _Segment(2e-4, 5e-4, 0.55, 0.65),     # 0.02%  -> 0.05%
    _Segment(5e-4, 1e-3, 0.65, 0.80),     # 0.05%  -> 0.10%
    _Segment(1e-3, 1.5e-3, 0.80, 0.92),   # 0.10%  -> 0.15%
)
_TERMINAL_PRICE = 0.95  # |delta| > 0.15%


def _interp(x: float, x0: float, x1: float, y0: float, y1: float) -> float:
    if x1 == x0:
        return y0
    t = (x - x0) / (x1 - x0)
    return y0 + t * (y1 - y0)


def archetapp_piecewise(abs_delta: float) -> float:
    """Archetapp piecewise price for the apparent winning token.

    ``abs_delta`` is a non-negative fractional return (e.g. 0.0003 == 0.03%).

    Segment boundaries are inclusive on the right (the listed breakpoint values
    — 0.005%, 0.02%, 0.05%, 0.10%, 0.15% — belong to the segment ending there).
    Values strictly greater than the final breakpoint (0.15%) use the terminal
    price ``0.95``.

    Raises ``ValueError`` for negative inputs or NaN.
    """
    if abs_delta != abs_delta:  # NaN check without importing math
        raise ValueError("abs_delta must not be NaN")
    if abs_delta < 0:
        raise ValueError(f"abs_delta must be >= 0, got {abs_delta!r}")
    if abs_delta > _ARCHETAPP_SEGMENTS[-1].abs_delta_hi:
        return _TERMINAL_PRICE
    for seg in _ARCHETAPP_SEGMENTS:
        if abs_delta <= seg.abs_delta_hi:
            return _interp(abs_delta, seg.abs_delta_lo, seg.abs_delta_hi, seg.price_lo, seg.price_hi)
    return _TERMINAL_PRICE  # unreachable; kept as defensive guarantee


# Default pricing function used by the backtest. Swappable via `set_pricing_model`
# at the application boundary (e.g. cli.py) when a real order-book model is available.
_active_model: PricingModel = archetapp_piecewise


def price_winner(abs_delta: float) -> float:
    return _active_model(abs_delta)


def set_pricing_model(model: PricingModel) -> None:
    """Override the active pricing model. Intended for alternative experiments; the
    default Archetapp model is what the primary backtest run uses."""
    global _active_model
    _active_model = model


def reset_pricing_model() -> None:
    global _active_model
    _active_model = archetapp_piecewise


# Convenience registry for alternative models (extensible; empty by default).
AVAILABLE_MODELS: dict[str, Callable[[float], float]] = {
    "archetapp_piecewise": archetapp_piecewise,
}
