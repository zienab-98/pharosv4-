"""Pharos on Streamlit: everything in ONE app (no separate server). Agents run in a background thread inside the Streamlit process.
Run locally:  pip install -r requirements.txt && streamlit run streamlit_app.py
Streamlit Community Cloud: main file = streamlit_app.py. Optional secrets: PHAROS_LLM="1", ANTHROPIC_API_KEY, TELEGRAM_TOKEN, TELEGRAM_CHAT_ID."""
import os, threading, time
from datetime import datetime
from zoneinfo import ZoneInfo

try:   # Streamlit secrets -> env vars (so agent.py / llm_agent.py see them)
    import streamlit as st
    for _k in ("PHAROS_LLM", "ANTHROPIC_API_KEY", "TELEGRAM_TOKEN", "TELEGRAM_CHAT_ID"):
        if _k in st.secrets: os.environ.setdefault(_k, str(st.secrets[_k]))
except Exception: pass
os.environ.setdefault("PHAROS_DB", os.path.join(os.environ.get("TMPDIR", "/tmp"), "pharos.db"))

import numpy as np, pandas as pd
import streamlit as st
import common, agent, scenarios, server
from adapters import ingest
from common import conn

HERE = os.path.dirname(os.path.abspath(__file__))
CAIRO = ZoneInfo("Africa/Cairo")
SEV_COLOR = {0: "#5f6368", 1: "#1e8e3e", 2: "#f9ab00", 3: "#f29900", 4: "#e8710a", 5: "#d93025"}
st.set_page_config(page_title="Pharos: Live Monitoring", page_icon="🗼", layout="wide")

@st.cache_resource
def start_agents():
    """One agent loop per server process, shared by all browser sessions."""
    llm = None
    if os.environ.get("PHAROS_LLM") == "1" and os.environ.get("ANTHROPIC_API_KEY"):
        from llm_agent import LLMReviewer; llm = LLMReviewer()
    threading.Thread(target=agent.run_forever, args=(conn, llm), daemon=True).start()
    return True

@st.cache_resource
def get_detector():
    if not os.path.exists(server.MODEL_PATH): return None
    import detector; return detector.Detector(server.MODEL_PATH)

hhmmss = lambda ts: datetime.fromtimestamp(ts, CAIRO).strftime("%H:%M:%S")
start_agents()

def act(alert_id, what):
    c = conn(); c.execute("UPDATE alerts SET status=?, responded_ts=? WHERE id=? AND status IN ('sent','escalated')",
                          ("confirmed" if what == "confirm" else "false_alarm", time.time(), int(alert_id))); c.commit()

def reset():
    c = conn(); c.executescript("DELETE FROM events; DELETE FROM alerts; DELETE FROM feed; DELETE FROM sources;"); c.commit()

st.title("🗼 Pharos: Live Monitoring")
st.caption("Seeing danger before it arrives")
with st.sidebar:
    refresh = st.select_slider("Refresh every (s)", options=[1, 2, 3, 5, 10], value=2)
    st.caption(f"Vision model: {'ready' if os.path.exists(server.MODEL_PATH) else 'missing (models/yolov8n.onnx)'}")
    st.caption(f"LLM reviewer: {'on' if os.environ.get('PHAROS_LLM') == '1' and os.environ.get('ANTHROPIC_API_KEY') else 'off'}")

tab_live, tab_cam = st.tabs(["Live dashboard", "Camera detection"])

with tab_live:
    @st.fragment(run_every=refresh)
    def live():
        s = server.state(); k = s["kpi"]
        c = st.columns(5)
        for col, (label, val) in zip(c, [("Alerts", k["alerts"]), ("High (4-5)", k["high"]), ("Awaiting operator", k["awaiting"]),
                                         ("Avg response (s)", k["avg_response"] if k["avg_response"] is not None else "-"), ("False alarms", k["false_alarms"])]):
            col.metric(label, val)
        left, right = st.columns([3, 2], gap="large")
        with left:
            st.subheader("Map")
            df = pd.DataFrame(s["locations"]); df["color"] = df["severity"].map(SEV_COLOR); df["size"] = 120 + df["severity"] * 80
            st.map(df, latitude="lat", longitude="lon", color="color", size="size", zoom=10)
            with st.expander("Demo scenarios (simulated sources)", expanded=True):
                cols = st.columns(4)
                for i, name in enumerate(s["scenarios"]):
                    if cols[i % 4].button(name, key=f"sc_{name}", width="stretch"):
                        threading.Thread(target=scenarios.run, args=(name, None, lambda *_: None), daemon=True).start()
                st.caption('"silent": a sensor promises a heartbeat, then stops; a source-down alert appears after ~15 s.')
                if st.button("Reset all data", key="reset"): reset(); st.rerun(scope="fragment")
            st.subheader("Sources")
            if s["sources"]:
                src = pd.DataFrame(s["sources"]); src["last seen"] = src["last_seen"].map(hhmmss)
                src["expects"] = src["interval"].map(lambda v: f"every {v:g} s" if v else "-")
                st.dataframe(src[["name", "kind", "last seen", "expects", "status"]], hide_index=True, width="stretch")
            else: st.info("No sources yet. Run a scenario.")
            st.subheader("Incoming feed: raw message → adapter → unified event")
            if s["feed"]:
                fd = pd.DataFrame(s["feed"]); fd["time"] = fd["ts"].map(hhmmss)
                st.dataframe(fd[["time", "source", "raw", "result"]], hide_index=True, width="stretch")
            else: st.caption("Nothing received yet.")
        with right:
            st.subheader("Active alerts")
            if not s["alerts"]: st.success("No alerts. All quiet.")
            for a in s["alerts"]:
                with st.container(border=True):
                    dot = {1: "🟢", 2: "🟡", 3: "🟠", 4: "🟠", 5: "🔴"}.get(a["severity"], "⚪")
                    st.markdown(f"{dot} **#{a['id']} {a['location']}** · severity **{a['severity']}/5** · `{a['status']}`" + (f" · `{a['count']} reports merged`" if a["count"] > 1 else ""))
                    st.caption(f"To: {a['recipients']} · {hhmmss(a['ts'])}"); st.caption(f"Why: {a['reasons']}"); st.write(a["message"])
                    img = a.get("image")
                    if img and img.startswith("snapshots/") and os.path.exists(os.path.join(HERE, img)): st.image(os.path.join(HERE, img), width=260)
                    if a["status"] in ("sent", "escalated"):
                        b1, b2 = st.columns(2)
                        if b1.button("Confirm and dispatch", key=f"c{a['id']}", type="primary", width="stretch"): act(a["id"], "confirm"); st.rerun(scope="fragment")
                        if b2.button("False alarm", key=f"f{a['id']}", width="stretch"): act(a["id"], "false_alarm"); st.rerun(scope="fragment")
    live()

with tab_cam:
    st.write("Take a photo of a road scene (or a toy truck / phone held in front of the camera). Streamlit cannot stream continuous video, "
             "so this is single-photo detection: you decide whether a stopped vehicle is reported.")
    det = get_detector()
    if det is None:
        st.warning("Vision model missing. Put `yolov8n.onnx` in `models/` (see README) and redeploy.")
    else:
        c1, c2, c3 = st.columns(3)
        site = c1.selectbox("Site", list(common.LOCATIONS)); watch = c2.selectbox("Watch", ["heavy", "vehicle", "any"], format_func={"heavy": "trucks and buses", "vehicle": "any vehicle", "any": "any object (demo)"}.get)
        hazmat = c3.checkbox("Hazmat (demo flag)"); still = st.slider("Seconds the vehicle has been stopped (operator estimate)", 0, 60, 20)
        pic = st.camera_input("Camera") or st.file_uploader("...or upload a photo", type=["jpg", "jpeg", "png"])
        if pic:
            import cv2, detector
            img = cv2.imdecode(np.frombuffer(pic.getvalue(), np.uint8), cv2.IMREAD_COLOR)
            dets = det.detect(img, 0.25, detector.VEHICLES if watch != "any" else None)
            dets = [d for d in dets if detector.WATCH[watch] is None or d[4] in detector.WATCH[watch]]
            for x1, y1, x2, y2, k, sc in dets:
                cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 200, 0), 2)
                cv2.putText(img, f"{detector.COCO[k] if k < 80 else k} {sc:.2f}", (int(x1), max(14, int(y1) - 5)), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 200, 0), 2)
            st.image(img[:, :, ::-1], caption=f"{len(dets)} object(s) detected")
            if dets and st.button("Report as abnormal stop", type="primary"):
                os.makedirs(os.path.join(HERE, "snapshots"), exist_ok=True); path = os.path.join("snapshots", f"{int(time.time())}_STREAMLIT-CAM.jpg")
                cv2.imwrite(os.path.join(HERE, path), img)
                ingest(conn(), "camera", dict(camera="STREAMLIT-CAM", site=site, object=watch, still_sec=still, hazmat=int(hazmat), traffic=min(1, len(dets) / 12), image=path))
                st.success("Event sent. See the Live dashboard tab.")
