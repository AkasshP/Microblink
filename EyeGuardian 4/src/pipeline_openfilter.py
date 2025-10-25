import yaml
from of_compat.shims import Pipeline
from of_compat.wrappers import (
    YOLOEyeNode, EyeROINode, BlinkNode, PupilNode, GazeNode,
    RednessNode, AmbientNode, TemporalAggNode, RateNode,
    AnalyticsNode, CoachingNode, NotifierSink, EyeMotionNode
)
from models.load_yolo import ensure_yolo_weights, load_ultralytics
from models.load_hf_vision import login_from_env, load_sample_pipeline
from services.ambient_sensor import AmbientSensor


def build(config_path: str, thresholds_path: str):
    """Builds the EyeGuardian OpenFilter pipeline with robust defaults."""
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f) or {}
    with open(thresholds_path, "r") as f:
        thr = yaml.safe_load(f) or {}

    # Hugging Face setup (non-fatal)
    login_from_env()
    if (cfg.get("huggingface", {}) or {}).get("enabled"):
        _ = load_sample_pipeline((cfg.get("huggingface", {}) or {}).get("sample_model_id"))

    # Load YOLO
    weights_cfg = (cfg.get("models", {}) or {})
    weights = weights_cfg.get("yolo_face_weights", "")
    w = ensure_yolo_weights(weights) if weights else None
    yolo = load_ultralytics(w, fallback_name=weights_cfg.get("yolo_fallback", "yolov8n"))
    min_face_conf = float(weights_cfg.get("min_face_conf", 0.35))

    ambient = AmbientSensor()

    # Threshold groups (safe defaults)
    t_blink = thr.get("blink", {}) or {}
    t_temp = thr.get("temporal", {}) or {}
    t_rates = thr.get("rates", {}) or {}
    t_amb = thr.get("ambient", {}) or {}
    t_red = thr.get("redness", {}) or {}
    t_open = thr.get("openness", {}) or {}

    # Build the pipeline
    pipe = Pipeline([])

    pipe.add(YOLOEyeNode(model=yolo, conf=0.25, min_face_conf=min_face_conf))
    pipe.add(EyeROINode())
    pipe.add(BlinkNode(
        thresh_blink=float(t_blink.get("var_drop_blink", 35.0)),
        thresh_micro=float(t_blink.get("var_drop_micro", 15.0)),
        closed_thresh=float(t_open.get("closed_thresh", 0.30)),
        open_thresh=float(t_open.get("open_thresh", 0.65)),
        baseline_window=int(t_open.get("baseline_window", 30)),
        min_closed_frames_for_blink=int(t_blink.get("min_closed_frames_for_blink", 2)),
        min_open_frames_to_clear=int(t_blink.get("min_open_frames_to_clear", 2)),
        refractory_sec=float(t_blink.get("refractory_sec", 0.25)),
        median_filter=int(t_open.get("median_filter", 5)),
    ))
    pipe.add(PupilNode())
    pipe.add(GazeNode())
    pipe.add(RednessNode())
    pipe.add(AmbientNode(sensor=ambient))
    pipe.add(TemporalAggNode(window=int(t_temp.get("smoothing_window", 5))))
    pipe.add(RateNode(window_sec=int(t_rates.get("window_sec", 60))))
    pipe.add(AnalyticsNode(
        max_no_blink_ms=int(t_blink.get("max_no_blink_ms", 8000)),
        center_alert_sec=int(t_blink.get("center_alert_sec", 10)),
        overlay_hold_after_blink_sec=float(t_blink.get("overlay_hold_after_blink_sec", 2.0)),
    ))
    pipe.add(CoachingNode(
        ideal_blink_min=tuple(t_rates.get("ideal_blink_min", [12, 25])),
        ideal_luma=tuple(t_amb.get("ideal_luma", [120, 180])),
        redness_warn=float(t_red.get("red_ratio_warn", 0.18)),
    ))
    pipe.add(EyeMotionNode())
    pipe.add(NotifierSink())

    return pipe, cfg, thr, ambient
