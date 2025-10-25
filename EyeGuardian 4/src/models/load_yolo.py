
from __future__ import annotations
def ensure_yolo_weights(local_path: str): 
    import pathlib; p=pathlib.Path(local_path); return str(p) if p.exists() and p.is_file() else None
def load_ultralytics(model_path: str | None, fallback_name: str="yolov8n"):
    try:
        from ultralytics import YOLO
    except Exception: return None
    try:
        if model_path: return YOLO(model_path)
    except Exception: pass
    try: return YOLO(fallback_name)
    except Exception: return None
