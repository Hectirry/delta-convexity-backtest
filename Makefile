.PHONY: install test fetch smoke backtest report clean

install:
	pip install -e '.[dev]'

test:
	pytest

fetch:
	python -m delta_convexity.cli fetch

smoke:
	pytest tests/test_smoke_parity.py -v

backtest:
	python -m delta_convexity.cli backtest

report:
	python -m delta_convexity.cli report

clean:
	rm -rf .pytest_cache __pycache__ .ruff_cache
	find . -type d -name __pycache__ -exec rm -rf {} +
