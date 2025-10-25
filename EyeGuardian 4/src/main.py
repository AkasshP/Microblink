import time
import cv2
import streamlit as st

from pipeline_openfilter import build
from ui.dashboard import render_dashboard, explain

CFG = "config/pipeline.yaml"
THR = "config/thresholds.yaml"


def _init_state():
    if "pipe" not in st.session_state:
        pipe, cfg, thr, ambient = build(CFG, THR)
        st.session_state["pipe"] = pipe
        st.session_state["cfg"] = cfg
        st.session_state["thr"] = thr
        st.session_state["ambient"] = ambient
    if "cap" not in st.session_state:
        st.session_state["cap"] = cv2.VideoCapture(0)  # default webcam
    if "running" not in st.session_state:
        st.session_state["running"] = True


def _read_frame():
    cap = st.session_state["cap"]
    ok, frame = cap.read()
    if not ok or frame is None:
        return None
    return cv2.flip(frame, 1)  # mirror view (optional)


def _rerun():
    # Streamlit >= 1.29 has st.rerun(); older builds used experimental_rerun
    if hasattr(st, "rerun"):
        st.rerun()
    else:
        st.experimental_rerun()  # type: ignore[attr-defined]


def main():
    st.set_page_config(page_title="EyeGuardian", layout="wide")
    st.title("EyeGuardian")

    _init_state()
    pipe = st.session_state["pipe"]
    thr = st.session_state["thr"]

    c1, c2, c3 = st.columns(3)
    if c1.button("Start", width="stretch"):
        st.session_state["running"] = True
    if c2.button("Pause", width="stretch"):
        st.session_state["running"] = False
    if c3.button("Rebuild Pipeline", width="stretch"):
        pipe, cfg, thr_new, ambient = build(CFG, THR)
        st.session_state["pipe"] = pipe
        st.session_state["cfg"] = cfg
        st.session_state["thr"] = thr_new
        st.session_state["ambient"] = ambient
        thr = thr_new
        st.success("Pipeline rebuilt.")

    explain()

    if not st.session_state["running"]:
        st.info("Paused. Click Start to resume.")
        return

    frame = _read_frame()
    if frame is None:
        st.error("Camera not available. Check permissions / device.")
        return

    # run one pass of the pipeline
    data = pipe.run_once({"frame": frame})

    # dashboard (adds to a single, persistent session-long graph)
    render_dashboard(data, thr)

    # optional camera preview with face box
    faces = data.get("faces", [])
    if frame is not None:
        for (x1, y1, x2, y2) in faces:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        st.image(
            cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
            channels="RGB",
            width="stretch",   # new API
        )

    time.sleep(0.03)  # ~33 ms cadence
    _rerun()


if __name__ == "__main__":
    main()
