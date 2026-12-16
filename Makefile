.PHONY: setup test lint benchmark sqi app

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

app:
	$(PYTHON) -m uvicorn pulselab.app.server:app --host 127.0.0.1 --port 8000
