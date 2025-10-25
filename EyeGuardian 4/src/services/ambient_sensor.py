from __future__ import annotations
import numpy as np

class AmbientSensor:
    """
    Simple ambient luminance estimator.
    Call update_from_frame(frame_bgr) each frame; read last_luma (0..255).
    """
    def __init__(self):
        self.last_luma = None

    def update_from_frame(self, frame_bgr):
        if frame_bgr is None:
            return
        # BT.601 luma ≈ 0.299 R + 0.587 G + 0.114 B
        y = 0.114 * frame_bgr[..., 0] + 0.587 * frame_bgr[..., 1] + 0.299 * frame_bgr[..., 2]
        self.last_luma = float(np.clip(np.mean(y), 0, 255))
