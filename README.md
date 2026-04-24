# delta-convexity-backtest

Isolated backtest of the `delta_convexity_v1` hypothesis for Polymarket BTC 5-minute markets.

**Scope.** This repo is intentionally decoupled from any production bot. It does not import, call,
or depend on `polybot-btc5m`, `Trading-Edge-App`, or any broker client that can place real orders.
Only public REST data endpoints (Binance spot klines, Bybit V5 spot klines) are used.

## Hypothesis

> In the zone where `|delta| ∈ [0.02%, 0.08%]` measured at T-60s before window close, the real
> probability that the apparent T-60 winner is the T-0 winner is *greater* than the probability
> implied by the token price (Archetapp piecewise pricing model). I.e., the market under-reacts
> to small deltas.

Validated independently on Binance spot and Bybit spot; edge is accepted only if it appears in
both feeds with comparable magnitude.

## Layout

```
src/delta_convexity/
  config.py            # period, buckets, bankroll, seed, symbol
  core/
    fees.py            # Polymarket V3 fee model + runtime verification
    pricing.py         # Archetapp piecewise token pricing
    delta.py           # data contracts + bucket classification
    windows.py         # 5-minute window iterator
  data/                # fetchers + parquet cache (added next sprint)
  analysis/            # aggregation, cross-validation, stability, Kelly
  plots/
  cli.py               # orchestrator (added next sprint)
tests/                 # invariants, fees, pricing, windows, smoke parity
```

## Usage

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e '.[dev]'
cp .env.example .env

pytest                       # unit tests (invariants, fees V3, pricing)
make fetch                   # caches 6 months of Binance + Bybit klines
make smoke                   # 3-day cross-source parity sanity
make backtest                # full pipeline
make report                  # resumen.md + plots
```

Results are written to `$BACKTEST_RESULTS_DIR/{run_ts}/{binance,bybit,cross}/`.
Default is `~/delta-convexity-results`.
