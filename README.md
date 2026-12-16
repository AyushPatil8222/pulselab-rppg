# PulseLab

> Local-first, camera-based heart rate / HRV monitoring with a reproducible robustness benchmark.
> **Disclaimer**: Research and wellness use only. **NOT a medical device.**

## Architecture

```mermaid
flowchart LR
    Cam["Webcam / Dataset Video"] --> Deg["Degradations (Phase 1)\nBrightness, Noise, H.264 CRF,\nResolution, FPS"]
    Deg --> ROI["MediaPipe FaceLandmarker\n(Forehead + Cheeks ROI)"]
    ROI --> Classical["Classical rPPG\n(POS / CHROM)"]
    Deg --> Neural["open-rppg Neural\n(FacePhys, PhysNet, TSCAN)"]
    Classical --> SQI["Signal Quality Index (Phase 2)\nRule-Based (0-100) + Logistic Regression"]
    Neural --> SQI
    Classical --> Metrics["Benchmark Metrics (Phase 1)\nMAE, RMSE, Pearson r -> /results"]
    Neural --> Metrics
    SQI --> Live["Live App (Phase 3)\nFastAPI WebSocket + React/Tailwind UI"]
```

## Setup (Windows 11, PowerShell)

```powershell
# 1. Create Python 3.11 virtual environment and install Python dependencies
uv venv --python 3.11 .venv
uv pip install --python .\.venv\Scripts\python.exe -e ".[dev]"

# 2. Build the React frontend (for serving via FastAPI)
cd frontend
npm install
npm run build
cd ..
```

## How to Run Each Phase

```powershell
# Tests and linter
.\tasks.ps1 test
.\tasks.ps1 lint

# Phase 0: Feasibility & CPU latency check for open-rppg
.\tasks.ps1 feasibility

# Phase 1: Robustness benchmark (requires dataset in data/ — see data/README.md)
.\tasks.ps1 benchmark

# Phase 2: SQI subject-split evaluation & coverage-vs-MAE plot
.\tasks.ps1 sqi

# Phase 3: Live local webcam app (http://127.0.0.1:8000)
.\tasks.ps1 app
```

*(Equivalent `make setup`, `make test`, `make lint`, `make benchmark`, `make sqi`, `make app` targets are also in [Makefile](Makefile).)*

## Results & Measured Baselines
- **Phase 0 CPU feasibility** (measured on Windows 11 CPU with [scripts/check_open_rppg.py](scripts/check_open_rppg.py); see [FEASIBILITY.md](FEASIBILITY.md)):
  - `FacePhys.rlap` `process_video` (300 frames, 640×480): `18.39 ms/frame` (5.517 s total; `66.786 s` initial model load/JIT).
  - `FacePhys.rlap` `process_faces_tensor` (300 frames, synthetic 72 BPM): `12.20 ms/frame` cold, `12.21 ms/frame` warm (`69.84 BPM`, `SQI=0.897`).
  - `PhysNet.rlap` `process_faces_tensor`: `28.77 ms/frame` cold, `2.58 ms/frame` warm.
  - `TSCAN.rlap` `process_faces_tensor`: `11.15 ms/frame` cold, `2.93 ms/frame` warm.
- **Phase 1 & Phase 2 dataset benchmarks**: No dataset is bundled in `data/`. Once you place UBFC-rPPG (or PURE/MMPD) in `data/` per [data/README.md](data/README.md) and run `.\tasks.ps1 benchmark` and `.\tasks.ps1 sqi`, all CSVs, JSON metadata (git-commit-versioned), and plots (`error_vs_*.png`, `sqi_coverage_vs_mae.png`) are written to `results/`.

## Limitations & Comparison Against Published Papers
- **Published paper numbers vs real-world conditions**: Papers on UBFC-rPPG and PURE typically report < 1–3 BPM MAE under controlled studio lighting, minimal head motion, and uncompressed/high-bitrate video. Real webcam streams experience inter-frame H.264 compression, automatic exposure shifts, and motion artifacts that rapidly degrade pulsatile SNR.
- **Lighting**: Low-light scaling reduces green-channel SNR and increases camera sensor shot noise.
- **Motion**: Rigid and non-rigid head motion introduces specular reflection changes larger than the sub-percent PPG signal.
- **Skin tone**: Higher melanin absorption attenuates green-channel modulation depth; diverse skin-tone evaluation (e.g., MMPD) is important before drawing general conclusions.
- **Camera quality & compression**: Aggressive H.264 CRF and low frame rates (< 15 fps) attenuate or alias higher heart-rate harmonics.

## Licensing & Weights
- **PulseLab code**: Original project code.
- **`open-rppg` package**: MIT License (Copyright (c) 2025 Kegang Wang).
- **Pretrained weights** (bundled in `open-rppg` at `rppg/weights/`): Remain the intellectual property of their respective original paper authors and are governed by each original publication/repository's license.
