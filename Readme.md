graph TD
A[User Webcam Feed] --> B[utils/video.py (Frame Capture)]
B --> C[models/load_yolo.py (Eye Detection)]
C --> D[models/load_hf_vision.py (Eye State Classification)]
D --> E[pipeline_openfilter.py (Blink Counting & Fatigue Index)]
E --> F[ui/dashboard.py (Streamlit Visualization)]
G[services/ambient_sensor.py (Light Input)] --> E
F --> H[main.py (System Orchestrator)]
