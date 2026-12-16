# PulseLab Phase 0 — Feasibility Report

> Wellness & research use only. Not a medical device.

## Environment
- **OS**: Windows 11
- **Python**: CPython 3.11.7 in `./.venv` (via `uv venv --python 3.11 .venv`)
- **Execution**: CPU only (`JAX devices: [CpuDevice(id=0)]`, `ORT providers: ['AzureExecutionProvider', 'CPUExecutionProvider']`)

## 1. Installation & Packaging Findings
- `open-rppg==0.1.1` installed cleanly on Windows 11 via `uv pip install`.
- **Dependency gap found & resolved**: `open-rppg==0.1.1` imports `pkg_resources` in `rppg/models.py` and `rppg/main.py` without declaring `setuptools` in `Requires-Dist`. Pinning `setuptools<81` (installed `80.10.2`, since `setuptools>=82` removed `pkg_resources`) in `pyproject.toml` and `requirements.txt` resolves this.
- **Runtime backend**: `open-rppg` uses **Keras 3 with the JAX backend** for rPPG neural models and **ONNX Runtime** for BlazeFace face detection (`blaze_face.onnx` / `blaze_face_full.onnx`). PyTorch is not required.

## 2. Pretrained Weights & Licensing
- **Where weights come from**: No runtime download is performed. All 19 weight/model files (**84.47 MiB** total) are **bundled directly inside the PyPI wheel** at `.venv/Lib/site-packages/rppg/weights/`:
  - Neural rPPG weights (`.weights.h5`, `.rlap` and `.pure` variants): `FacePhys.rlap`, `PhysNet`, `TSCAN`, `EfficientPhys`, `PhysMamba`, `RhythmMamba`, `PhysFormer`, `ME`.
  - Face detectors: `blaze_face.onnx`, `blaze_face_full.onnx`, `blaze_face_short_range.tflite`.
- **License terms**: `open-rppg` source code is **MIT License** (Copyright (c) 2025 Kegang Wang). Per its `LICENSE` notice, the **bundled pretrained weights** remain the intellectual property of their respective original paper authors and are governed by each original publication/repository's license.

## 3. Verified `open-rppg` API (from installed `rppg/main.py`)
- **Model names** (`rppg.supported_models`) require dataset suffixes (`.rlap` or `.pure`):
  - Default: `'FacePhys.rlap'`
  - Others include `'PhysNet.rlap'`, `'PhysNet.pure'`, `'TSCAN.rlap'`, `'TSCAN.pure'`, `'EfficientPhys.rlap'`, `'PhysMamba.rlap'`, `'RhythmMamba.rlap'`, `'PhysFormer.rlap'` (not bare `'PhysNet'` / `'TSCAN'`).
- **Inference methods**:
  - `model.process_video(vid_path: str)` — decodes via PyAV, runs BlazeFace + Kalman box tracking + neural inference; returns `{'hr': float | None, 'SQI': float | None, 'hrv': dict, 'latency': float}` (or `None` if no signal).
  - `model.process_video_tensor(tensor, fps=30.0)` — accepts `(N, H, W, 3)` `uint8` RGB array.
  - `model.process_faces_tensor(tensor, fps=30.0)` — accepts pre-cropped `(N, H, W, 3)` `uint8` RGB face array.
  - `model.bvp(start=0, end=None, raw=False)` — returns `(bvp, ts)`.
  - `model.video_capture(vid_path=0)` — context manager for live capture; `model.preview` yields `(frame, box)`.

## 4. CPU Benchmark Results (`scripts/check_open_rppg.py`, 300 frames / 10s @ 30 fps)
| Model | Entrypoint | Load / Cold (incl. JIT) | Warm Run | Measured Output |
| :--- | :--- | :--- | :--- | :--- |
| `FacePhys.rlap` | `Model.__init__` | 66.786 s | — | — |
| `FacePhys.rlap` | `process_video` (640x480 MP4) | 5.517 s (18.39 ms/frame) | — | `hr=None` (synthetic oval not detected by BlazeFace) |
| `FacePhys.rlap` | `process_faces_tensor` (128x128 synthetic 72 BPM) | 3.660 s (12.20 ms/frame) | 3.662 s (12.21 ms/frame) | `hr=69.84 BPM`, `SQI=0.897` |
| `PhysNet.rlap` | `process_faces_tensor` (128x128) | 8.631 s (28.77 ms/frame) | 0.773 s (2.58 ms/frame) | `hr=None` (`Filtering failure` on uniform synthetic input) |
| `TSCAN.rlap` | `process_faces_tensor` (128x128) | 3.344 s (11.15 ms/frame) | 0.878 s (2.93 ms/frame) | `hr=None` (`Filtering failure` on uniform synthetic input) |

## 5. Risks & Blockers for Phase 1+
1. **Cold-start JIT latency**: `FacePhys.rlap` takes ~67 s to load/JIT-compile on CPU; subsequent calls are ~12–18 ms/frame (viable for 30 fps live inference once loaded, since 18.4 ms/frame < 33.3 ms budget, though `FacePhys` warm `process_faces_tensor` is ~12.2 ms/frame).
2. **Non-keyframe warning**: `open-rppg` warns that inter-frame compression (P/B frames) degrades the rPPG signal—directly motivating our Phase 1 H.264 CRF benchmark.
3. **Datasets**: Public datasets (UBFC-rPPG, MMPD/PURE) are not yet present in `data/` and must be downloaded manually before running Phase 1 benchmarks.
