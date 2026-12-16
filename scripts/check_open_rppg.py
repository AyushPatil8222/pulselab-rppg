"""Phase 0 feasibility check for open-rppg on Windows CPU."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import jax
import numpy as np
import onnxruntime as ort
import rppg


def make_synthetic_video(path: Path, n_frames: int = 300, fps: float = 30.0) -> None:
    """Create a synthetic 10s video with a pulsing skin-colored region."""
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = 480, 640
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter for {path}")

    rng = np.random.default_rng(42)
    t = np.arange(n_frames) / fps
    pulse = np.sin(2.0 * np.pi * 1.2 * t)  # 72 BPM

    for i in range(n_frames):
        frame = np.full((h, w, 3), 40, dtype=np.uint8)
        # Draw a simple face-like oval with subtle green-channel pulse
        g_val = int(np.clip(150 + 5 * pulse[i], 0, 255))
        cv2.ellipse(frame, (w // 2, h // 2), (90, 120), 0, 0, 360, (130, g_val, 190), -1)
        noise = rng.integers(-2, 3, size=frame.shape, dtype=np.int16)
        frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        writer.write(frame)
    writer.release()


def make_synthetic_face_tensor(n_frames: int = 300, fps: float = 30.0) -> np.ndarray:
    """Create a synthetic (N, 128, 128, 3) uint8 RGB face tensor with a 72 BPM pulse."""
    t = np.arange(n_frames) / fps
    pulse = np.sin(2.0 * np.pi * 1.2 * t)
    tensor = np.zeros((n_frames, 128, 128, 3), dtype=np.uint8)
    tensor[:, :, :, 0] = 185
    tensor[:, :, :, 1] = np.clip(145 + 6 * pulse[:, None, None], 0, 255).astype(np.uint8)
    tensor[:, :, :, 2] = 125
    return tensor


def main() -> None:
    print("JAX devices:", jax.devices())
    print("ORT providers:", ort.get_available_providers())
    print("Supported models:", rppg.supported_models)

    weights_dir = Path(rppg.__file__).resolve().parent / "weights"
    weight_files = sorted(weights_dir.glob("*"))
    total_mb = sum(f.stat().st_size for f in weight_files if f.is_file()) / (1024 * 1024)
    print(f"Bundled weights dir: {weights_dir} ({len(weight_files)} files, {total_mb:.2f} MiB)")

    sample_video = Path("results/sample_test.mp4")
    n_frames = 300
    fps = 30.0
    make_synthetic_video(sample_video, n_frames=n_frames, fps=fps)

    print("\n--- Testing FacePhys.rlap process_video (300 frames, 10s @ 30fps) ---")
    t0 = time.perf_counter()
    model = rppg.Model("FacePhys.rlap")
    t_load = time.perf_counter() - t0
    print(f"Model load time: {t_load:.3f} s")

    t1 = time.perf_counter()
    res_vid = model.process_video(str(sample_video))
    t_vid = time.perf_counter() - t1
    print(f"process_video time: {t_vid:.3f} s ({t_vid * 1000 / n_frames:.2f} ms/frame)")
    print(f"process_video result: {res_vid}")
    print(f"video_statistic:\n{model.video_statistic}")

    face_tensor = make_synthetic_face_tensor(n_frames=n_frames, fps=fps)
    for model_name in ["FacePhys.rlap", "PhysNet.rlap", "TSCAN.rlap"]:
        print(f"\n--- Testing {model_name} process_faces_tensor (300 frames) ---")
        m = rppg.Model(model_name)
        t_warm0 = time.perf_counter()
        m.process_faces_tensor(face_tensor, fps=fps)
        t_warm = time.perf_counter() - t_warm0

        t_run0 = time.perf_counter()
        r2 = m.process_faces_tensor(face_tensor, fps=fps)
        t_run = time.perf_counter() - t_run0

        print(
            f"Cold (incl. JIT): {t_warm:.3f} s ({t_warm * 1000 / n_frames:.2f} ms/frame) | "
            f"Warm: {t_run:.3f} s ({t_run * 1000 / n_frames:.2f} ms/frame)"
        )
        print(f"Output: hr={r2.get('hr') if r2 else None}, SQI={r2.get('SQI') if r2 else None}")


if __name__ == "__main__":
    main()
