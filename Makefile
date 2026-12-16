.PHONY: setup test lint benchmark sqi

PYTHON := .venv/Scripts/python.exe
PYTEST := .venv/Scripts/pytest.exe
RUFF := .venv/Scripts/ruff.exe

setup:
	uv venv --python 3.11 .venv
	uv pip install --python $(PYTHON) -e ".[dev]"

test:
	$(PYTEST) -v

lint:
	$(RUFF) check src tests scripts

benchmark:
	$(PYTHON) -m pulselab.benchmark --config configs/default.yaml

sqi:
	$(PYTHON) -m pulselab.sqi.cli --config configs/default.yaml
