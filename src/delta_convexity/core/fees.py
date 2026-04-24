"""Polymarket fee model V3 (effective April 2026) for crypto binary markets.

Design notes
------------

- V3 is a linear schedule peaking at p=0.50 and decaying to 0 at the extremes. The tope
  for the crypto category is 1.80% at p=0.50. This module applies V3 uniformly to every
  window in the backtest, regardless of the historical regime that was in effect on that
  date. Rationale: the relevant P&L for an operational decision is the P&L we will face
  going forward, not the P&L under regimes that no longer exist.

- V3 is `fee_rate(p) = MAX_FEE_RATE * (1 - 2 * |p - 0.5|)`. This is the structural
  assumption encoded in this module. It MUST be verified against the official docs at
  `https://docs.polymarket.com/trading/fees` by `verify_fee_v3_against_docs()` before any
  backtest run. If the docs published formula disagrees, the backtest aborts.

- Maker rebate for the crypto category is 20% of the taker fee (different from the 25%
  used in other categories). This backtest is taker-only; `maker_rebate()` is exported
  for future maker-side strategies but is not called here.

Sources
-------
- Official: https://docs.polymarket.com/trading/fees (authoritative)
- Context on V1 vs V3 transition: brief from project owner, 2026-04-24.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any

import requests

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------------------
# Constants — V3 crypto
# --------------------------------------------------------------------------------------
CATEGORY = "crypto"
MAX_FEE_RATE = 0.018  # 1.80% taker fee at p=0.50
MAKER_REBATE_FRACTION = 0.20  # 20% of taker fee (crypto category)

DOCS_URL = "https://docs.polymarket.com/trading/fees"
DOCS_FETCH_TIMEOUT_SECONDS = 10


# --------------------------------------------------------------------------------------
# Core formula
# --------------------------------------------------------------------------------------
def fee_rate_v3(p: float) -> float:
    """Fraction of notional charged per share, at token price ``p``.

    V3 linear schedule for the crypto category:

        fee_rate(p) = MAX_FEE_RATE * (1 - 2 * |p - 0.5|)

    Peaks at ``p=0.50`` (MAX_FEE_RATE), decays linearly to 0 at ``p=0`` and ``p=1``.

    Raises ``ValueError`` if ``p`` is outside [0, 1].
    """
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"p must be in [0, 1], got {p!r}")
    return MAX_FEE_RATE * (1.0 - 2.0 * abs(p - 0.5))


def taker_fee(shares: float, p: float) -> float:
    """Total taker fee in USDC for ``shares`` at price ``p``."""
    if shares < 0:
        raise ValueError(f"shares must be non-negative, got {shares!r}")
    return shares * fee_rate_v3(p)


def maker_rebate(shares: float, p: float) -> float:
    """Maker rebate in USDC for crypto category (20% of taker fee).

    NOT USED in this backtest — we always take liquidity. Exported to document the
    constant for future maker-side strategies; forgetting that crypto is 20% (while
    other categories are 25%) would silently over-credit rebates.
    """
    return taker_fee(shares, p) * MAKER_REBATE_FRACTION


# --------------------------------------------------------------------------------------
# Runtime verification against official docs
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class VerificationResult:
    ok: bool
    details: str
    doc_snapshot_excerpt: str


class FeeVerificationError(RuntimeError):
    """Raised when the docs cannot be fetched or when the published formula disagrees
    with what is hardcoded in this module. Backtest must not proceed in either case."""


def _fetch_docs_text() -> str:
    resp = requests.get(DOCS_URL, timeout=DOCS_FETCH_TIMEOUT_SECONDS)
    resp.raise_for_status()
    return resp.text


def _extract_crypto_max_fee(html_or_md: str) -> float | None:
    """Best-effort parse of the crypto category max fee rate from the docs page.

    We look for common phrasings like ``1.80%`` or ``1.8%`` in proximity to the word
    ``crypto``. If the docs layout changes in a way the regex can't follow, we return
    ``None`` so the caller aborts and a human reviews.
    """
    text = re.sub(r"\s+", " ", html_or_md)
    # Find any "crypto" occurrence and scan a window around it for a percent literal.
    for match in re.finditer(r"(?i)crypto", text):
        start = max(0, match.start() - 400)
        end = min(len(text), match.end() + 400)
        window = text[start:end]
        pct = re.search(r"(\d+(?:\.\d+)?)\s*%", window)
        if pct:
            try:
                return float(pct.group(1)) / 100.0
            except ValueError:
                continue
    return None


def verify_fee_v3_against_docs(*, strict: bool = True) -> VerificationResult:
    """Verify hardcoded V3 fee structure against docs.polymarket.com/trading/fees.

    On mismatch or fetch failure, raises ``FeeVerificationError`` when ``strict=True``
    (the default). Per explicit user instruction: a silent miscomputed fee applied
    uniformly to ~52k windows is worse than a 10-minute human triage. Do not downgrade
    to a warning.
    """
    try:
        doc_text = _fetch_docs_text()
    except requests.RequestException as exc:
        msg = f"Failed to fetch {DOCS_URL}: {exc!r}"
        logger.error(msg)
        if strict:
            raise FeeVerificationError(msg) from exc
        return VerificationResult(ok=False, details=msg, doc_snapshot_excerpt="")

    parsed_max = _extract_crypto_max_fee(doc_text)
    excerpt = doc_text[:500]

    if parsed_max is None:
        msg = (
            "Could not parse crypto max fee from docs page. Layout may have changed. "
            "Human review required — do not run backtest until verified manually."
        )
        logger.error(msg)
        if strict:
            raise FeeVerificationError(msg)
        return VerificationResult(ok=False, details=msg, doc_snapshot_excerpt=excerpt)

    # Tolerance: 0.0005 == 5 bps. Anything closer is considered a match given parsing noise.
    if abs(parsed_max - MAX_FEE_RATE) > 5e-4:
        msg = (
            f"Docs max fee rate {parsed_max:.4f} disagrees with hardcoded "
            f"MAX_FEE_RATE={MAX_FEE_RATE:.4f}. Update fees.py and re-review tests."
        )
        logger.error(msg)
        if strict:
            raise FeeVerificationError(msg)
        return VerificationResult(ok=False, details=msg, doc_snapshot_excerpt=excerpt)

    ok_msg = f"V3 crypto max fee verified: docs={parsed_max:.4f}, hardcoded={MAX_FEE_RATE:.4f}"
    logger.info(ok_msg)
    return VerificationResult(ok=True, details=ok_msg, doc_snapshot_excerpt=excerpt)


# --------------------------------------------------------------------------------------
# Diagnostic summary (for logging / resumen.md)
# --------------------------------------------------------------------------------------
def fee_model_summary() -> dict[str, Any]:
    return {
        "version": "V3",
        "category": CATEGORY,
        "max_fee_rate": MAX_FEE_RATE,
        "formula": "fee_rate(p) = MAX_FEE_RATE * (1 - 2 * |p - 0.5|)",
        "maker_rebate_fraction": MAKER_REBATE_FRACTION,
        "docs_url": DOCS_URL,
    }
