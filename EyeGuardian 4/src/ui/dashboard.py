from __future__ import annotations
import time
from typing import Dict, Any, Tuple
import numpy as np
import cv2
import streamlit as st
import matplotlib.pyplot as plt  # using matplotlib avoids Altair/py3.14 issues


def render_sidebar(cfg, thr):
    st.sidebar.header("Source")
    source = st.sidebar.radio("Input", ["Webcam", "Video file", "Demo"], index=0)
    uploaded = None
    if source == "Video file":
        uploaded = st.sidebar.file_uploader("Upload a video (mp4/avi/mov/mkv)", type=["mp4", "avi", "mov", "mkv"])
    st.sidebar.header("Config")
    st.sidebar.json(cfg)
    st.sidebar.header("Thresholds")
    st.sidebar.json(thr)
    return source, uploaded


def _readability_tags(data: Dict[str, Any], thr: Dict) -> Tuple[str, str, str]:
    br = data.get("blink_rate_per_min")
    rr = data.get("agg_red_ratio")
    gaze = data.get("agg_gaze_offscreen") or 0.0

    if br is None:
        blink_health = "—"
    elif br < thr["rates"]["ideal_blink_min"][0]:
        blink_health = "Low (blink more)"
    elif br > thr["rates"]["ideal_blink_min"][1]:
        blink_health = "High"
    else:
        blink_health = "Good"

    if (br is not None and br < thr["rates"]["ideal_blink_min"][0]) or (
        rr is not None and rr > thr["redness"]["red_ratio_warn"]
    ):
        dry_eye = "Possible"
    else:
        dry_eye = "Unlikely"

    focus = "Steady" if gaze < 0.25 else ("Shifting" if gaze < 0.5 else "Often off-screen")
    return blink_health, dry_eye, focus


def _init_session():
    # persistent session-wide series
    if "series" not in st.session_state:
        st.session_state["series"] = {"t": [], "open_score": [], "is_open": []}
    # alert slot
    if "alert_slot" not in st.session_state:
        st.session_state["alert_slot"] = st.empty()
    # eye lock warmup
    if "first_ok_eyes_ts" not in st.session_state:
        st.session_state["first_ok_eyes_ts"] = None


def _update_series(data: Dict[str, Any]):
    t_now = time.time()
    st.session_state["series"]["t"].append(t_now)
    st.session_state["series"]["open_score"].append(float(data.get("eye_open_score") or 0.0))
    st.session_state["series"]["is_open"].append(1 if data.get("is_open") else 0)
    # no trimming → full session history


def _plot_openness():
    t_list = st.session_state["series"]["t"]
    if not t_list:
        return
    t0 = t_list[0]
    xs = [round(t - t0, 2) for t in t_list]
    ys = st.session_state["series"]["open_score"]

    plt.figure(figsize=(8, 3))
    plt.plot(xs, ys)
    plt.ylim(0, 1)
    plt.xlabel("seconds (since session start)")
    plt.ylabel("openness (0=closed, 1=open)")
    plt.tight_layout()
    st.pyplot(plt.gcf(), clear_figure=True)


def render_dashboard(data: Dict[str, Any], thr: Dict):
    _init_session()

    # high-level tags
    blink_health, dry_eye, focus = _readability_tags(data, thr)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Blink health", blink_health)
    c2.metric("Dry-eye risk", dry_eye)
    c3.metric("Focus stability", focus)
    fs = data.get("fatigue_score")
    c4.metric("Eye comfort (score)", f"{fs:.0f}" if fs is not None else "—")

    # metrics
    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Blink rate (/min)", f"{(data.get('blink_rate_per_min') or 0):.1f}")
    c6.metric("Micro-blink (/min)", f"{(data.get('microblink_rate_per_min') or 0):.1f}")
    c7.metric("Eye speed", f"{(data.get('eye_speed') or 0):.1f}")
    al = data.get("ambient_luma")
    ideal_lo, ideal_hi = thr["ambient"]["ideal_luma"]
    c8.metric("Brightness", f"{al:.0f} (ideal {ideal_lo}-{ideal_hi})" if al is not None else "—")

    tips = data.get("coaching_tips", [])
    if tips:
        st.info(" • " + "\n• ".join(tips))

    st.caption("Gaze offscreen (avg of last window)")
    st.progress(min(1.0, float(data.get("agg_gaze_offscreen") or 0.0)))

    # eye focus view
    roi = data.get("eye_rois", [])
    if roi:
        st.subheader("Eye focus view")
        st.image(
            cv2.cvtColor(roi[0], cv2.COLOR_BGR2RGB),
            channels="RGB",
            width="stretch",  # new API
        )

    # session-long plot
    st.subheader("Eye openness over time")
    _update_series(data)
    _plot_openness()

    # top-bar alert (only when eyes detected + warmed up + no blink > threshold)
    slot = st.session_state["alert_slot"]
    ok_eyes = bool(data.get("faces")) and bool(data.get("eye_rois"))
    threshold = int(thr.get("blink", {}).get("center_alert_sec", 10))
    since_last = float(data.get("since_last_blink_s") or 0.0)

    if ok_eyes and st.session_state["first_ok_eyes_ts"] is None:
        st.session_state["first_ok_eyes_ts"] = time.time()
    warm = False
    if st.session_state["first_ok_eyes_ts"] is not None:
        warm = (time.time() - st.session_state["first_ok_eyes_ts"]) >= 2.0

    if ok_eyes and warm and since_last > threshold:
        slot.warning(f"Please blink (no blink for {since_last:.1f}s)")
    else:
        slot.empty()


def explain():
    with st.expander("What is this?"):
        st.markdown(
            """
**EyeGuardian** focuses on your eyes:

- Human-friendly labels (Blink health, Dry-eye risk, Focus stability, Eye comfort).
- Blink & micro-blink rates, eye speed, brightness band, redness proxy.
- **Top-bar alert** only when eyes are detected and you haven't blinked for a while.
- The alert disappears automatically as soon as a blink is detected.
"""
        )
