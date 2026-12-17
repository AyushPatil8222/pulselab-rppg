param(
    [Parameter(Position=0)]
    [ValidateSet("setup", "test", "lint", "feasibility", "benchmark", "sqi", "app", "app-https")]
    [string]$Task = "test"
)

$ErrorActionPreference = "Stop"
$Python = ".\.venv\Scripts\python.exe"
$Pytest = ".\.venv\Scripts\pytest.exe"
$Ruff = ".\.venv\Scripts\ruff.exe"

switch ($Task) {
    "setup" {
        uv venv --python 3.11 .venv
        uv pip install --python $Python -e ".[dev]"
    }
    "test" {
        & $Pytest -v
    }
    "lint" {
        & $Ruff check src tests scripts
    }
    "feasibility" {
        & $Python scripts/check_open_rppg.py
    }
    "benchmark" {
        & $Python -m pulselab.benchmark --config configs/default.yaml
    }
    "sqi" {
        & $Python -m pulselab.sqi.cli --config configs/default.yaml
    }
    "app" {
        & $Python -m uvicorn pulselab.app.server:app --host 127.0.0.1 --port 8000
    }
    "app-https" {
        & $Python scripts/run_https.py
    }
}
