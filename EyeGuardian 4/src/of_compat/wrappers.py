from __future__ import annotations

import time
from typing import Dict, Any
import numpy as np
import cv2
from collections import deque

from .shims import Filter

# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------
def _ensure_frame(x):
    """Return (frame, data_dict). Accept either raw frame or dict with 'frame'."""
    if isinstance(x, dict):
        return x.get("frame"), x
    return x, {}

# ---------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------
class YOLOEyeNode(Filter):
    """
    Face detector wrapper. Accepts an ultralytics.YOLO model (may be None).
    Only admits detections above min_face_conf to stabilize the ROI.
    """
    def __init__(self, model=None, conf: float = 0.25, min_face_conf: float = 0.35):
        super().__init__("YOLOEyeNode")
        self.conf = float(conf)
        self.model = model
        self.min_face_conf = float(min_face_conf)

    def __call__(self, x) -> dict:
        frame, data = _ensure_frame(x)
        if frame is None:
            return data or {"frame": None, "faces": []}

        h, w = frame.shape[:2]
        faces = []
        if self.model is not None:
            try:
                results = self.model.predict(frame, verbose=False, conf=self.conf)
                for r in results:
                    if hasattr(r, "boxes") and r.boxes is not None:
                        xyxy = r.boxes.xyxy.cpu().numpy()
                        confs = r.boxes.conf.cpu().numpy() if hasattr(r.boxes, "conf") else [1.0] * len(xyxy)
                        for b, c in zip(xyxy, confs):
                            if float(c) < self.min_face_conf:
                                continue
                            x1, y1, x2, y2 = map(int, b[:4])
                            faces.append((x1, y1, x2, y2))
            except Exception:
                faces = []

        # fallback: center box if no faces
        if not faces:
            size = max(1, min(h, w) // 3)
            x1 = w // 2 - size // 2
            y1 = h // 2 - size // 2
            faces = [(x1, y1, x1 + size, y1 + size)]

        data.update({"frame": frame, "faces": faces})
        return data


class EyeROINode(Filter):
    """Crop a crude eye region from the first detected face (upper third)."""
    def __init__(self):
        super().__init__("EyeROINode")

    def __call__(self, x) -> dict:
        frame, data = _ensure_frame(x)
        faces = (data or {}).get("faces", [])
        rois = []
        for (x1, y1, x2, y2) in faces[:1]:  # use first face
            face = frame[max(0, y1):y2, max(0, x1):x2]
            if face.size == 0:
                continue
            h, w = face.shape[:2]
            roi = face[0:h // 3, :]  # top third ≈ eyes
            if roi.size > 0:
                rois.append(roi)
        (data or {}).update({"frame": frame, "faces": faces, "eye_rois": rois})
        return data


class BlinkNode(Filter):
    """
    Robust blink detector:
      - eye_open_score in [0,1] from multiple cues (real 0→closed, 1→open)
      - median filter + EMA smoothing
      - hysteresis with consecutive-frame runs
      - refractory to prevent double-count
    """
    def __init__(
        self,
        thresh_blink: float = 35.0,
        thresh_micro: float = 15.0,
        closed_thresh: float = 0.35,
        open_thresh: float = 0.55,
        baseline_window: int = 30,
        min_closed_frames_for_blink: int = 2,
        min_open_frames_to_clear: int = 2,
        refractory_sec: float = 0.25,
        median_filter: int = 5,
    ):
        super().__init__("BlinkNode")
        self.th_b = float(thresh_blink)
        self.th_m = float(thresh_micro)
        self.closed_thresh = float(closed_thresh)
        self.open_thresh = float(open_thresh)
        self.var_hist = deque(maxlen=int(baseline_window))

        self.median_k = max(1, int(median_filter))
        self._score_buf = deque(maxlen=self.median_k)
        self.ema = None
        self.prev_var = None

        # state
        now = time.time()
        self.last_blink_ts = now
        self.last_micro_ts = now
        self.last_blink_event_ts = 0.0
        self.state_open = True

        self.closed_run = 0
        self.open_run = 0
        self.min_closed = max(1, int(min_closed_frames_for_blink))
        self.min_open = max(1, int(min_open_frames_to_clear))
        self.refractory = float(refractory_sec)

    def _open_score(self, roi_bgr: np.ndarray) -> float:
        """Return p(open) in [0,1]. Higher when eye is open, lower when closed."""
        gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)

        # ----- features -----
        # texture variance (open eye has more texture)
        v = float(np.var(gray))
        self.var_hist.append(v)
        base = float(np.mean(self.var_hist)) if len(self.var_hist) > 5 else (self.prev_var or v)
        base = max(base, 1e-3)
        var_norm = np.clip(v / base, 0.0, 2.0)    # 0..2
        var_feat = float(var_norm / 2.0)          # 0..1, higher = more open

        # darkness (closed eyelid darker)
        _, dark = cv2.threshold(gray, 40, 255, cv2.THRESH_BINARY_INV)
        dark_ratio = float(np.mean(dark > 0))     # 0..1, higher = darker = more closed
        bright_feat = float(np.clip(1.0 - dark_ratio, 0.0, 1.0))

        # edge energy (open eye more edges)
        edges = cv2.Sobel(gray, cv2.CV_16S, 1, 1, ksize=3)
        edge_energy = float(np.mean(np.abs(edges))) / 255.0
        edge_feat = float(np.clip(edge_energy, 0.0, 1.0))

        # pupil proxy (dark area fraction)
        _, inv = cv2.threshold(gray, 30, 255, cv2.THRESH_BINARY_INV)
        dark_frac = float(np.sum(inv > 0)) / float(gray.size)     # 0..1
        pupil_open = float(np.clip(dark_frac, 0.0, 1.0))          # higher = more open (rough)

        # ----- open vs close evidence -----
        open_feat  = 0.45 * var_feat + 0.25 * bright_feat + 0.20 * edge_feat + 0.10 * pupil_open
        close_feat = 0.60 * dark_ratio + 0.30 * (1.0 - var_feat) + 0.10 * (1.0 - edge_feat)

        # probability of open
        eps = 1e-6
        p_open = float(np.clip(open_feat / (open_feat + close_feat + eps), 0.0, 1.0))

        self.prev_var = v
        return p_open

    def __call__(self, x) -> dict:
        _, data = _ensure_frame(x)
        rois = data.get("eye_rois", [])
        faces = data.get("faces", [])
        blink = False
        micro = False

        # If no eyes, don't fabricate states/alerts
        if not faces or not rois:
            data.update({
                "eye_open_score": None,
                "is_open": None,
                "blink": False,
                "micro_blink": False,
            })
            return data

        # compute and smooth open score
        raw = self._open_score(rois[0])
        self._score_buf.append(raw)
        med = float(np.median(self._score_buf))
        alpha = 0.25  # EMA smoothing
        self.ema = med if self.ema is None else (1 - alpha) * self.ema + alpha * med
        open_score = float(self.ema)

        # hysteresis + consecutive-frame runs
        now = time.time()
        if open_score < self.closed_thresh:
            self.closed_run += 1
            self.open_run = 0
            if self.state_open and self.closed_run >= self.min_closed:
                if (now - self.last_blink_event_ts) >= self.refractory:
                    blink = True
                    self.state_open = False
                    self.last_blink_ts = now
                    self.last_blink_event_ts = now
        elif open_score > self.open_thresh:
            self.open_run += 1
            self.closed_run = 0
            if not self.state_open and self.open_run >= self.min_open:
                self.state_open = True
        # else: gap → no change

        # micro-blink from fast variance drop
        if self.prev_var is not None and len(self.var_hist) >= 1:
            if (self.prev_var - float(self.var_hist[-1])) > self.th_m:
                micro = True
                self.last_micro_ts = now

        data.update({
            "eye_open_score": open_score,
            "is_open": bool(self.state_open),
            "blink": blink,
            "micro_blink": micro,
            "last_blink_ts": self.last_blink_ts,
            "last_micro_ts": self.last_micro_ts,
        })
        return data


class PupilNode(Filter):
    """Very rough pupil 'size' proxy via thresholding (demo only)."""
    def __init__(self):
        super().__init__("PupilNode")

    def __call__(self, x) -> dict:
        _, data = _ensure_frame(x)
        rois = data.get("eye_rois", [])
        pupil_size = None
        if rois:
            gray = cv2.cvtColor(rois[0], cv2.COLOR_BGR2GRAY)
            _, th = cv2.threshold(gray, 30, 255, cv2.THRESH_BINARY_INV)
            pupil_size = int(np.sum(th > 0))
        data["pupil_size"] = pupil_size
        return data


class GazeNode(Filter):
    """Toy 'gaze offscreen' heuristic using centroid of eye ROI edges."""
    def __init__(self):
        super().__init__("GazeNode")
    def __call__(self, x) -> dict:
        _, data = _ensure_frame(x)
        rois = data.get("eye_rois", [])
        off = False
        if rois:
            gray = cv2.cvtColor(rois[0], cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 50, 150)
            ys, xs = np.where(edges > 0)
            if xs.size:
                cx = np.mean(xs)
                w = gray.shape[1]
                off = (cx < 0.2 * w) or (cx > 0.8 * w)
        data["gaze_offscreen"] = off
        return data


class RednessNode(Filter):
    """Simple sclera redness proxy by red channel ratio in ROI."""
    def __init__(self):
        super().__init__("RednessNode")
    def __call__(self, x) -> dict:
        _, data = _ensure_frame(x)
        rois = data.get("eye_rois", [])
        rr = 0.0
        if rois:
            roi = rois[0]
            r = roi[..., 2].astype(np.float32)
            g = roi[..., 1].astype(np.float32) + 1e-3
            b = roi[..., 0].astype(np.float32) + 1e-3
            rr = float(np.mean(r / ((g + b) / 2.0)))
        data["red_ratio"] = rr
        return data


class AmbientNode(Filter):
    """Attach ambient luminance (from services.ambient_sensor)."""
    def __init__(self, sensor):
        super().__init__("AmbientNode")
        self.sensor = sensor
    def __call__(self, x) -> dict:
        frame, data = _ensure_frame(x)
        # update from the current frame so last_luma is live
        if frame is not None and hasattr(self.sensor, "update_from_frame"):
            try:
                self.sensor.update_from_frame(frame)
            except Exception:
                pass
        data["ambient_luma"] = self.sensor.last_luma
        return data


class TemporalAggNode(Filter):
    """Smooth a few scalar metrics over a sliding window."""
    def __init__(self, window: int = 5):
        super().__init__("TemporalAggNode")
        self.window = int(window)
        self.history: list[dict] = []
    def __call__(self, x) -> dict:
        _, data = _ensure_frame(x)
        self.history.append({
            "red_ratio": data.get("red_ratio"),
            "pupil_size": data.get("pupil_size"),
            "gaze_offscreen": 1 if data.get("gaze_offscreen") else 0,
        })
        self.history = self.history[-self.window:]
        if self.history:
            rr_vals = [h["red_ratio"] for h in self.history if h["red_ratio"] is not None]
            ps_vals = [h["pupil_size"] for h in self.history if h["pupil_size"] is not None]
            rr = float(np.mean(rr_vals)) if rr_vals else None
            ps = float(np.mean(ps_vals)) if ps_vals else None
            go = float(np.mean([h["gaze_offscreen"] for h in self.history]))
        else:
            rr = ps = go = None
        data["agg_red_ratio"] = rr
        data["agg_pupil_size"] = ps
        data["agg_gaze_offscreen"] = go
        return data


class RateNode(Filter):
    """Track blink & micro-blink rates per minute with rolling window."""
    def __init__(self, window_sec: int = 60):
        super().__init__("RateNode")
        self.window = int(window_sec)
        self.blinks = deque()
        self.micros = deque()
    def __call__(self, x) -> dict:
        _, data = _ensure_frame(x)
        now = time.time()
        if data.get("blink"):
            self.blinks.append(now)
        if data.get("micro_blink"):
            self.micros.append(now)
        while self.blinks and now - self.blinks[0] > self.window:
            self.blinks.popleft()
        while self.micros and now - self.micros[0] > self.window:
            self.micros.popleft()
        data["blink_rate_per_min"] = len(self.blinks) * (60.0 / self.window)
        data["microblink_rate_per_min"] = len(self.micros) * (60.0 / self.window)
        return data


class AnalyticsNode(Filter):
    """Alert logic with post-blink hold-off + human-only gating."""
    def __init__(
        self,
        max_no_blink_ms: int = 8000,
        center_alert_sec: int = 10,
        overlay_hold_after_blink_sec: float = 2.0,
    ):
        super().__init__("AnalyticsNode")
        self.max_no_blink_ms = int(max_no_blink_ms)
        self.center_alert_sec = int(center_alert_sec)
        self.overlay_hold_after = float(overlay_hold_after_blink_sec)
        self._suppress_until = 0.0

    def __call__(self, x) -> dict:
        _, data = _ensure_frame(x)
        now = time.time()

        if data.get("blink"):
            self._suppress_until = now + self.overlay_hold_after

        faces = data.get("faces", [])
        rois = data.get("eye_rois", [])
        ok_eyes = bool(faces and rois)

        last = data.get("last_blink_ts", now) or now
        no_s = max(0.0, now - last)
        no_ms = no_s * 1000.0

        data["alert_no_blink"] = no_ms > self.max_no_blink_ms
        data["since_last_blink_s"] = round(no_s, 1)

        show = ok_eyes and (no_s > float(self.center_alert_sec)) and (now >= self._suppress_until)
        data["center_alert"] = bool(show)
        return data


class EyeMotionNode(Filter):
    """Approx eye 'speed' using mean absolute frame diff inside eye ROI."""
    def __init__(self):
        super().__init__("EyeMotionNode")
        self.prev_gray = None
    def __call__(self, x) -> dict:
        _, data = _ensure_frame(x)
        rois = data.get("eye_rois", [])
        spd = 0.0
        if rois:
            gray = cv2.cvtColor(rois[0], cv2.COLOR_BGR2GRAY)
            if self.prev_gray is not None and self.prev_gray.shape == gray.shape:
                spd = float(np.mean(cv2.absdiff(gray, self.prev_gray)))
            self.prev_gray = gray
        data["eye_speed"] = spd
        return data


class CoachingNode(Filter):
    """Combine metrics into a fatigue score (0–100) and coaching text."""
    def __init__(self, ideal_blink_min=(12, 25), ideal_luma=(120, 180), redness_warn=0.18):
        super().__init__("CoachingNode")
        self.ideal_b = tuple(ideal_blink_min)
        self.ideal_luma = tuple(ideal_luma)
        self.red_warn = float(redness_warn)
    def __call__(self, x) -> dict:
        _, data = _ensure_frame(x)
        score = 80.0
        tips = []

        br = data.get("blink_rate_per_min")
        mbr = data.get("microblink_rate_per_min")
        luma = data.get("ambient_luma")
        rr = data.get("agg_red_ratio")
        noblink = data.get("alert_no_blink")
        gaze_off = data.get("agg_gaze_offscreen") or 0.0

        if br is not None:
            lo, hi = self.ideal_b
            if br < lo:
                score -= 10; tips.append("Blink more often (20-20-20).")
            elif br > hi:
                score -= 5; tips.append("Very frequent blinking—possible dryness/strain.")
        if mbr is not None and mbr > 8:
            score -= 5; tips.append("High micro-blinks—relax your gaze.")
        if luma is not None:
            lo, hi = self.ideal_luma
            if luma < lo:
                score -= 7; tips.append("Increase ambient/screen brightness a bit.")
            elif luma > hi:
                score -= 7; tips.append("Reduce brightness or enable Night Shift.")
        if rr is not None and rr > self.red_warn:
            score -= 8; tips.append("Eye redness rising—take a short break.")
        if gaze_off > 0.4:
            score -= 5; tips.append("Looking off-screen often—reposition monitor.")
        if noblink:
            score -= 10; tips.append("No blink for a while—close eyes for 10s.")

        data["fatigue_score"] = max(0.0, min(100.0, score))
        data["coaching_tips"] = tips
        return data


class NotifierSink(Filter):
    """Placeholder sink."""
    def __init__(self):
        super().__init__("NotifierSink")
    def __call__(self, x) -> dict:
        return x if isinstance(x, dict) else {"frame": x}
