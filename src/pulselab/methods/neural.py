"""Neural rPPG inference wrapper around open-rppg."""

from __future__ import annotations

import numpy as np
import rppg


class OpenRPPGWrapper:
    """Caches open-rppg Model instances and extracts BVP signals from RGB tensors."""

    def __init__(self) -> None:
        self._models: dict[str, rppg.Model] = {}

    def get_model(self, model_name: str) -> rppg.Model:
        """Load and cache an open-rppg model by exact supported name."""
        if model_name not in rppg.supported_models:
            raise ValueError(
                f"Unsupported open-rppg model '{model_name}'. "
                f"Supported: {rppg.supported_models}"
            )
        if model_name not in self._models:
            self._models[model_name] = rppg.Model(model_name)
        return self._models[model_name]

    def extract_bvp(
        self,
        model_name: str,
        frames_rgb: np.ndarray,
        fps: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run open-rppg on (N, H, W, 3) uint8 RGB frames and return (bvp, timestamps)."""
        model = self.get_model(model_name)
        model.process_video_tensor(frames_rgb, fps=float(fps))
        bvp, ts = model.bvp(raw=False)
        return np.asarray(bvp, dtype=np.float64), np.asarray(ts, dtype=np.float64)
