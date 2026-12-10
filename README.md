# Pharos prototype v4

Dashboard + API + agents in one process. Standard-library server; vision needs only `numpy`, `onnxruntime`, `opencv`.

## Run
    ./run.sh                      # or: pip install -r requirements.txt && python server.py
    open http://localhost:8000    # buttons trigger simulated scenarios

## Real detection (one-time model export, on your machine)
    pip install ultralytics
    yolo export model=yolov8n.pt format=onnx imgsz=640 opset=12
    mv yolov8n.onnx models/
Then in the dashboard press **Start camera** (laptop webcam, works on localhost or HTTPS). Frames go to the server, boxes come back, an object still for N seconds becomes an `abnormal_stop` event. "any object (demo)" mode lets you test with a phone or a toy held still.
On a video file: `python detector.py --video clip.mp4 --hazmat --save out.mp4 [--server https://your-app --token ...]`

## What changed from v3
- Streamlit/Ultralytics/PyTorch removed; ONNX Runtime instead (small image, deploys on Render). Linux/macOS/Windows.
- Laptop camera from the browser; same adapters/agents as every other source.
- Duplicate events for the same place + type within 45 s merge into one alert (`N reports merged`).
- Source watchdog: a source that promised a heartbeat and went silent raises a `source_down` alert (to Maintenance). Try scenario `silent`.
- Optional LLM reviewer with tool calling (`PHAROS_LLM=1`, `ANTHROPIC_API_KEY`): rules are the floor, the model may raise severity by 1 at most, falls back to rules on any failure.
- Bad messages are logged as `invalid`, never crash the pipeline. `PHAROS_TOKEN` protects all POSTs. Hours use Cairo time.

## API
`POST /api/ingest/{gps|tilt|gas|camera}` raw JSON · `POST /api/heartbeat {kind,device,interval}` · `POST /api/frame?camera=&site=&watch=&stop=&hazmat=` (JPEG body) · `GET /api/state` · `POST /api/alerts/{id}/{confirm|false_alarm}`

## Deploy (Render)
Push the folder (including `models/yolov8n.onnx`) to GitHub, create a Blueprint from `render.yaml`, set `PHAROS_TOKEN`. SQLite lives in /tmp: data resets on redeploy (fine for a demo).

## Tests
    python -m unittest discover -s tests     # 30 tests: adapters, risk scores vs. the brief, merge, escalation, watchdog, tracker, ONNX decode, LLM guardrails, HTTP API

## Not done / not verified
- `yolov8n.onnx` was not available where this was built: the detector's pre/post-processing is unit-tested on synthetic tensors, but **not yet run on real video or webcam**. Do that first.
- LLM reviewer tested with a fake transport only, not the live API.
- Still planned: speed estimation, smoke/fire model, road-sign output, measured evaluation (Section 9 of the brief), real map tiles (the map is schematic SVG).
- Thresholds, restricted hours and cargo flag remain demo assumptions.

## Streamlit (single app, no separate server)
`streamlit_app.py` runs the dashboard AND the agents in one process. Local: `streamlit run streamlit_app.py`.
Streamlit Community Cloud: repo = this repo, main file = `streamlit_app.py`, Python 3.12 (Advanced settings). Optional Secrets: `PHAROS_LLM`, `ANTHROPIC_API_KEY`, `TELEGRAM_TOKEN`, `TELEGRAM_CHAT_ID`.
Limits: continuous webcam streaming is not possible in Streamlit (the Camera tab is single-photo); data lives in /tmp and resets when the app restarts; the HTTP API (`server.py`) is not exposed there.
