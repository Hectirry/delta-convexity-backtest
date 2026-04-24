"""Immutable configuration for the delta_convexity_v1 backtest.

Values here are intentionally hardcoded. Do not override via CLI flags — changing the
experimental design (period, buckets, sizing) must be an explicit code change reviewed
in git history, not a command-line tweak.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path

# --------------------------------------------------------------------------------------
# Period
# --------------------------------------------------------------------------------------
# 6 months ending 2026-04-24. If a source has a daily gap, the backtest trims to the
# intersection and logs which days were dropped in resumen.md.
PERIOD_START_ISO = "2025-10-24T00:00:00Z"
PERIOD_END_ISO = "2026-04-24T00:00:00Z"


def _parse_iso_utc(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00")).astimezone(timezone.utc)


PERIOD_START = _parse_iso_utc(PERIOD_START_ISO)
PERIOD_END = _parse_iso_utc(PERIOD_END_ISO)
PERIOD_START_TS = int(PERIOD_START.timestamp())
PERIOD_END_TS = int(PERIOD_END.timestamp())

# --------------------------------------------------------------------------------------
# Market
# --------------------------------------------------------------------------------------
SYMBOL = "BTCUSDT"
WINDOW_SECONDS = 300  # Polymarket 5m windows
T_MINUS_60_OFFSET = 240  # seconds into the window when T-60 price is sampled
KLINE_INTERVAL_SECONDS = 60  # 1m klines; boundaries align with Polymarket ts % 300 == 0

# --------------------------------------------------------------------------------------
# Buckets on |delta|, as fractional returns (not percents).
# 0.005% == 5e-5; 0.08% == 8e-4; etc.
# Pre-defined and non-tunable to prevent p-hacking.
# --------------------------------------------------------------------------------------
ABS_DELTA_BUCKETS_FRACTIONAL: tuple[tuple[float, float], ...] = (
    (0.0, 5e-5),
    (5e-5, 1e-4),
    (1e-4, 2e-4),
    (2e-4, 3e-4),
    (3e-4, 4e-4),
    (4e-4, 5e-4),
    (5e-4, 6e-4),
    (6e-4, 7e-4),
    (7e-4, 8e-4),
    (8e-4, 1e-3),
    (1e-3, 1.5e-3),
    (1.5e-3, float("inf")),
)

# Zone where the hypothesis is expected to fire. Used for divergence and summary.
CRITICAL_ZONE_FRACTIONAL = (2e-4, 8e-4)

# --------------------------------------------------------------------------------------
# Invariants
# --------------------------------------------------------------------------------------
MAX_ABS_DELTA_ALLOWED = 0.50  # |delta| >= 50% in 4 minutes == corrupted data
ORACLE_RISK_THRESHOLD = 5e-5  # |delta_final| < 0.005% flagged as Chainlink-divergence risk

# --------------------------------------------------------------------------------------
# Sizing / bankroll
# --------------------------------------------------------------------------------------
BANKROLL_USDC = 1000.0
SHARES_PER_TRADE = 5  # Polymarket minimum; first-cut sizing
KELLY_FRACTION = 0.25  # 1/4 Kelly for final simulation curve

# --------------------------------------------------------------------------------------
# Determinism
# --------------------------------------------------------------------------------------
RANDOM_SEED = 42
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_BCA_TRIGGER_N = 200  # re-run BCa for any bucket with n < this count

# --------------------------------------------------------------------------------------
# Cross-validation thresholds
# --------------------------------------------------------------------------------------
DIVERGENCE_ARTIFACT_THRESHOLD = 0.05  # |wr_bnc - wr_byb| in critical zone > 5% == suspect
ASYMMETRIC_GAP_WARN_THRESHOLD = 0.01  # warn in resumen.md if > 1% windows skipped

# --------------------------------------------------------------------------------------
# Paths (resolved lazily — cwd-dependent, .env-dependent)
# --------------------------------------------------------------------------------------
DEFAULT_RESULTS_DIR = "~/delta-convexity-results"
DEFAULT_CACHE_DIR = "./data/cache"


def results_dir() -> Path:
    p = os.environ.get("BACKTEST_RESULTS_DIR", DEFAULT_RESULTS_DIR)
    return Path(os.path.expanduser(p)).resolve()


def cache_dir() -> Path:
    p = os.environ.get("BACKTEST_CACHE_DIR", DEFAULT_CACHE_DIR)
    return Path(os.path.expanduser(p)).resolve()
