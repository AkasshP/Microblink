# EyeGuardian — OpenFilter + YOLO + Hugging Face (Hackathon Starter, Video‑Ready)

Now supports **webcam OR uploaded video files**, and reports:
- **Blink rate** and **micro‑blink rate** (per minute)
- **Ambient brightness guidance**
- **Redness proxy**
- **Simple fatigue score** with coaching tips

Run demo/webcam/video from the sidebar.

## Install & Run
```bash
python -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# Start UI
streamlit run src/main.py
```
