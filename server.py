"""Pharos server: dashboard + JSON API + agent loop, standard library only (plus numpy/onnxruntime/opencv for vision).
Run:  python server.py   (PORT env, default 8000)   Optional: PHAROS_TOKEN protects every POST (X-Token header)."""
import json, os, re, threading, time, hmac
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
import common, agent, scenarios
from adapters import ingest, ADAPTERS
from common import conn, LOCATIONS, touch_source

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.environ.get("PHAROS_MODEL_PATH", os.path.join(HERE, "models", "yolov8n.onnx"))
MAX_JSON, MAX_FRAME = 100_000, 3_000_000
_det, _det_lock, _trackers = None, threading.Lock(), {}

def _read(path):
    with open(path, "rb") as f: return f.read()

def get_detector():
    global _det
    with _det_lock:
        if _det is None:
            if not os.path.exists(MODEL_PATH): return None
            import detector; _det = detector.Detector(MODEL_PATH)
        return _det

def state():
    c = conn(); q = lambda sql, *a: [dict(r) for r in c.execute(sql, a).fetchall()]
    alerts = q("SELECT a.*, e.location, e.type, e.source, e.image FROM alerts a JOIN events e ON e.id=a.event_id ORDER BY a.id DESC LIMIT 30")
    allal = q("SELECT a.severity, a.status, a.ts, a.responded_ts, e.location FROM alerts a JOIN events e ON e.id=a.event_id")
    done = [a["responded_ts"] - a["ts"] for a in allal if a["responded_ts"]]
    sev = {}
    for a in allal:
        if a["status"] != "false_alarm": sev[a["location"]] = max(sev.get(a["location"], 0), a["severity"])
    now = time.time()
    return dict(now=now, kpi=dict(alerts=len(allal), high=sum(a["severity"] >= 4 for a in allal), awaiting=sum(a["status"] in ("sent", "escalated") for a in allal),
                                  avg_response=round(sum(done) / len(done), 1) if done else None, false_alarms=sum(a["status"] == "false_alarm" for a in allal)),
                locations=[dict(name=n, lat=la, lon=lo, severity=sev.get(n, 0)) for n, (la, lo) in LOCATIONS.items()], alerts=alerts,
                feed=q("SELECT ts,source,raw,result FROM feed ORDER BY id DESC LIMIT 10"),
                sources=q("SELECT name,kind,last_seen,interval,status FROM sources ORDER BY name"), model_ready=os.path.exists(MODEL_PATH),
                scenarios=list(scenarios.SC), watch=["heavy", "vehicle", "any"])

def process_frame(body, q):
    import cv2, numpy as np, detector
    det = get_detector()
    if det is None: return 503, dict(error="model_missing", hint=f"Put yolov8n.onnx at {MODEL_PATH} (see README: one export command).")
    img = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR)
    if img is None: return 400, dict(error="bad_image")
    cam = re.sub(r"[^\w\-]", "", q.get("camera", ["BROWSER-CAM"])[0])[:40] or "BROWSER-CAM"; site = q.get("site", ["Warraq Ring Road Bridge"])[0]
    if site not in LOCATIONS: return 400, dict(error="unknown_site")
    watch = q.get("watch", ["heavy"])[0]; watch = watch if watch in detector.WATCH else "heavy"
    stop = min(60.0, max(3.0, float(q.get("stop", ["8"])[0]))); hazmat = q.get("hazmat", ["0"])[0] == "1"
    c = conn(); touch_source(c, f"camera:{cam}", "camera", interval=5)          # frame stream = heartbeat; silence for 15 s raises source_down
    h, w = img.shape[:2]; dets = det.detect(img, 0.25, detector.VEHICLES if watch != "any" else None)
    key = (cam, watch)
    trk = _trackers.get(key)
    if trk is None or trk.stop_secs != stop: trk = _trackers[key] = detector.StopTracker(stop, detector.WATCH[watch])
    stopped, new = trk.update(dets, time.time(), w)
    for dur, _ in new:
        os.makedirs(os.path.join(HERE, "snapshots"), exist_ok=True); path = os.path.join("snapshots", f"{int(time.time())}_{cam}.jpg")
        for x1, y1, x2, y2, *_ in dets: cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 200, 0), 2)
        cv2.imwrite(os.path.join(HERE, path), img)
        ingest(c, "camera", dict(camera=cam, site=site, object=watch, still_sec=dur, hazmat=int(hazmat), traffic=min(1, len(dets) / 12), image=path))
    nb = lambda b: [b[0] / w, b[1] / h, b[2] / w, b[3] / h]
    return 200, dict(w=w, h=h, detections=[dict(box=nb(d[:4]), cls=detector.COCO[d[4]] if d[4] < 80 else str(d[4]), conf=round(d[5], 2)) for d in dets],
                     stopped=[dict(dur=round(d, 1), box=nb(b)) for d, b in stopped], event=bool(new))

class H(BaseHTTPRequestHandler):
    server_version = "Pharos"
    def log_message(self, *a): pass
    def send(self, code, obj, ctype="application/json", raw=None):
        data = raw if raw is not None else json.dumps(obj, default=str).encode()
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store"); self.send_header("X-Content-Type-Options", "nosniff"); self.end_headers(); self.wfile.write(data)
    def do_GET(self):
        p = urlparse(self.path).path
        if p == "/api/state": return self.send(200, state())
        if p == "/api/health": return self.send(200, dict(ok=True))
        if p.startswith("/snapshots/") and re.fullmatch(r"/snapshots/[\w\-.]+\.jpg", p):
            f = os.path.join(HERE, p.lstrip("/"))
            return self.send(200, None, "image/jpeg", _read(f)) if os.path.exists(f) else self.send(404, dict(error="not_found"))
        if p in ("/", "/index.html"): return self.send(200, None, "text/html; charset=utf-8", _read(os.path.join(HERE, "static", "index.html")))
        self.send(404, dict(error="not_found"))
    def do_POST(self):
        tok = os.environ.get("PHAROS_TOKEN")
        if tok and not hmac.compare_digest(self.headers.get("X-Token", ""), tok): return self.send(401, dict(error="token_required"))
        u = urlparse(self.path); p, q = u.path, parse_qs(u.query)
        n = int(self.headers.get("Content-Length") or 0)
        if n > (MAX_FRAME if p == "/api/frame" else MAX_JSON): return self.send(413, dict(error="too_large"))
        body = self.rfile.read(n)
        try:
            if p == "/api/frame": return self.send(*process_frame(body, q))
            if p.startswith("/api/ingest/"):
                kind = p.rsplit("/", 1)[1]
                if kind not in ADAPTERS: return self.send(404, dict(error="unknown_kind"))
                msg = json.loads(body or b"{}")
                if not isinstance(msg, dict): return self.send(400, dict(error="json_object_required"))
                ev = ingest(conn(), kind, msg); return self.send(200, dict(event=ev["type"] if ev else None))
            if p == "/api/heartbeat":
                m = json.loads(body); touch_source(conn(), f"{m['kind']}:{m['device']}", str(m["kind"]), float(m.get("interval", 30))); return self.send(200, dict(ok=True))
            m = re.fullmatch(r"/api/scenario/(\w+)", p)
            if m:
                if m[1] not in scenarios.SC: return self.send(404, dict(error="unknown_scenario"))
                threading.Thread(target=scenarios.run, args=(m[1], None, lambda *_: None), daemon=True).start(); return self.send(200, dict(started=m[1]))
            m = re.fullmatch(r"/api/alerts/(\d+)/(confirm|false_alarm)", p)
            if m:
                c = conn(); r = c.execute("UPDATE alerts SET status=?, responded_ts=? WHERE id=? AND status IN ('sent','escalated')",
                                          ("confirmed" if m[2] == "confirm" else "false_alarm", time.time(), int(m[1]))); c.commit()
                return self.send(200 if r.rowcount else 409, dict(updated=r.rowcount))
            if p == "/api/reset":
                c = conn(); c.executescript("DELETE FROM events; DELETE FROM alerts; DELETE FROM feed; DELETE FROM sources;"); c.commit(); _trackers.clear(); return self.send(200, dict(ok=True))
            self.send(404, dict(error="not_found"))
        except (ValueError, KeyError, TypeError) as e: self.send(400, dict(error="bad_request", detail=str(e)[:200]))
        except Exception as e: print("error:", repr(e), flush=True); self.send(500, dict(error="server_error"))

def make_server(port=0, host="127.0.0.1"): return ThreadingHTTPServer((host, port), H)

def main():
    llm = None
    if os.environ.get("PHAROS_LLM") == "1" and os.environ.get("ANTHROPIC_API_KEY"):
        from llm_agent import LLMReviewer; llm = LLMReviewer()
    threading.Thread(target=agent.run_forever, args=(conn, llm), daemon=True).start()
    port = int(os.environ.get("PORT", 8000)); print(f"Pharos dashboard: http://localhost:{port}  (model {'ready' if os.path.exists(MODEL_PATH) else 'MISSING - see README'}; LLM {'on' if llm else 'off'})", flush=True)
    make_server(port, os.environ.get("HOST", "0.0.0.0")).serve_forever()

if __name__ == "__main__": main()
