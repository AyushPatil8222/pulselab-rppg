# PulseLab

> Local-first, camera-based heart rate / HRV monitoring with a reproducible robustness benchmark.
> **Disclaimer**: Research and wellness use only. **NOT a medical device.**

## Setup (Windows 11, PowerShell)

```powershell
# Create Python 3.11 virtual environment and install dependencies
uv venv --python 3.11 .venv
uv pip install --python .\.venv\Scripts\python.exe -e ".[dev]"

# Run tests and lint
.\tasks.ps1 test
.\tasks.ps1 lint

# Run Phase 0 feasibility check
.\tasks.ps1 feasibility
```

## Licensing & Weights
- **PulseLab source code**: Original project code.
- **`open-rppg` package**: MIT License (Copyright (c) 2025 Kegang Wang).
- **Pretrained weights** (bundled in `open-rppg` at `rppg/weights/`): Remain the intellectual property of their respective original paper authors and are subject to the license terms of each original publication/repository.

## Status
- **Phase 0 (Setup & Feasibility)**: Complete. See [FEASIBILITY.md](FEASIBILITY.md).
- **Phase 1 (Benchmark Harness)**: Pending.
- **Phase 2 (Signal Quality Index)**: Pending.
- **Phase 3 (Live App)**: Pending.
