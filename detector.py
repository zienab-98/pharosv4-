"""Pharos vision: YOLOv8 via ONNX Runtime (no PyTorch needed) + stationary-object tracker.
Export the model once on your machine:  pip install ultralytics && yolo export model=yolov8n.pt format=onnx imgsz=640 opset=12
then copy yolov8n.onnx to models/.  CLI on a video file:  python detector.py --video clip.mp4 --site "Warraq Ring Road Bridge" --hazmat --save out.mp4"""
import argparse, os, sys, time, json, urllib.request
import numpy as np, cv2

COCO = ("person bicycle car motorcycle airplane bus train truck boat traffic_light fire_hydrant stop_sign parking_meter bench bird cat dog horse sheep cow "
        "elephant bear zebra giraffe backpack umbrella handbag tie suitcase frisbee skis snowboard sports_ball kite baseball_bat baseball_glove skateboard "
        "surfboard tennis_racket bottle wine_glass cup fork knife spoon bowl banana apple sandwich orange broccoli carrot hot_dog pizza donut cake chair "
        "couch potted_plant bed dining_table toilet tv laptop mouse remote keyboard cell_phone microwave oven toaster sink refrigerator book clock vase "
        "scissors teddy_bear hair_drier toothbrush").split()
HEAVY, VEHICLES = {5, 7}, {2, 3, 5, 7}          # bus, truck | car, motorcycle, bus, truck
WATCH = {"heavy": HEAVY, "vehicle": VEHICLES, "any": None}   # "any" = demo mode: every object class (e.g. a phone held to a laptop camera)

def letterbox(img, size=640):
    h, w = img.shape[:2]; r = min(size / h, size / w); nh, nw = round(h * r), round(w * r)
    out = np.full((size, size, 3), 114, np.uint8); top, left = (size - nh) // 2, (size - nw) // 2
    out[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh)); return out, r, left, top

def decode(out, r, left, top, shape, conf=0.25, iou=0.45, classes=None):
    """YOLOv8 raw output (1, 4+nc, N) -> list of (x1,y1,x2,y2,cls,score) in original-image pixels."""
    p = out[0].T; cls_scores = p[:, 4:]; cls = cls_scores.argmax(1); sc = cls_scores.max(1)
    m = sc >= conf
    if classes is not None: m &= np.isin(cls, list(classes))
    p, cls, sc = p[m], cls[m], sc[m]
    if not len(sc): return []
    h, w = shape[:2]
    x1 = np.clip((p[:, 0] - p[:, 2] / 2 - left) / r, 0, w); y1 = np.clip((p[:, 1] - p[:, 3] / 2 - top) / r, 0, h)
    x2 = np.clip((p[:, 0] + p[:, 2] / 2 - left) / r, 0, w); y2 = np.clip((p[:, 1] + p[:, 3] / 2 - top) / r, 0, h)
    keep = cv2.dnn.NMSBoxes([[float(a), float(b), float(c - a), float(d - b)] for a, b, c, d in zip(x1, y1, x2, y2)], sc.tolist(), conf, iou)
    return [(float(x1[i]), float(y1[i]), float(x2[i]), float(y2[i]), int(cls[i]), float(sc[i])) for i in np.array(keep).flatten()]

class Detector:
    def __init__(self, path="models/yolov8n.onnx", size=640):
        import onnxruntime as ort
        self.s = ort.InferenceSession(path, providers=["CPUExecutionProvider"]); self.inp = self.s.get_inputs()[0].name; self.size = size
    def detect(self, bgr, conf=0.25, classes=None):
        img, r, left, top = letterbox(bgr, self.size)
        blob = np.ascontiguousarray(img[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
        return decode(self.s.run(None, {self.inp: blob})[0], r, left, top, bgr.shape, conf, 0.45, classes)

class StopTracker:
    """Tracks stopped SPOTS (not track ids): an object that stays within a small radius for `stop_secs` is reported once.
    `shift` lets a moving camera/drone compensate drift. Reports only objects of the `heavy` classes (None = all)."""
    def __init__(self, stop_secs=8, heavy=HEAVY, gap=5.0): self.stop_secs, self.heavy, self.gap = stop_secs, heavy, gap; self.spots, self.last_t = [], None
    def update(self, dets, t, width, shift=(0.0, 0.0)):
        if self.last_t is not None and t - self.last_t > self.gap: self.spots = []      # stream was interrupted: start fresh
        self.last_t = t; rad = 0.05 * width
        for x1, y1, x2, y2, k, _ in dets:
            xy = np.array([(x1 + x2) / 2 + shift[0], (y1 + y2) / 2 + shift[1]]); heavy = int(self.heavy is None or k in self.heavy)
            s = next((s for s in self.spots if np.hypot(*(s["xy"] - xy)) < rad), None)
            if s is None: self.spots.append(dict(xy=xy, t0=t, t1=t, heavy=heavy, box=(x1, y1, x2, y2), done=False))
            else:   # anchor stays at the first position: a creeping vehicle leaves the radius instead of dragging the spot along
                s["t1"] = t; s["heavy"] += heavy; s["box"] = (x1, y1, x2, y2)
        stopped, new = [], []
        for s in self.spots:
            dur = s["t1"] - s["t0"]
            if dur >= 3 and s["heavy"] >= 2 and t - s["t1"] < 2:
                stopped.append((dur, s["box"]))
                if dur >= self.stop_secs and not s["done"]: s["done"] = True; new.append((dur, s["box"]))
        self.spots = [s for s in self.spots if t - s["t1"] < 3]
        return stopped, new

def emit(msg, server=None, token=None):
    """Send one camera message: to a running server (--server URL) or straight into the local database."""
    if server:
        req = urllib.request.Request(server.rstrip("/") + "/api/ingest/camera", json.dumps(msg).encode(), {"content-type": "application/json", **({"X-Token": token} if token else {})})
        urllib.request.urlopen(req, timeout=10).read()
    else:
        from common import conn; from adapters import ingest; ingest(conn(), "camera", msg)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--video", required=True); ap.add_argument("--site", default="Warraq Ring Road Bridge")
    ap.add_argument("--hazmat", action="store_true", help="demo flag: COCO models cannot know the cargo"); ap.add_argument("--stop-secs", type=float, default=8)
    ap.add_argument("--model", default="models/yolov8n.onnx"); ap.add_argument("--conf", type=float, default=0.25); ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--watch", choices=list(WATCH), default="heavy"); ap.add_argument("--save"); ap.add_argument("--server"); ap.add_argument("--token", default=os.environ.get("PHAROS_TOKEN"))
    a = ap.parse_args()
    if not os.path.exists(a.model): sys.exit(f"model not found: {a.model}\n{__doc__}")
    det, trk = Detector(a.model), StopTracker(a.stop_secs, WATCH[a.watch]); cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25; W, H = int(cap.get(3)), int(cap.get(4)); idx, prev, cam = 0, None, np.zeros(2)
    out = cv2.VideoWriter(a.save, cv2.VideoWriter_fourcc(*"mp4v"), fps / a.stride, (W, H)) if a.save else None; reported = False
    while cap.isOpened():
        ok, frame = cap.read()
        if not ok: break
        idx += 1
        if (idx - 1) % a.stride: continue
        t = (idx - 1) / fps; g = cv2.cvtColor(cv2.resize(frame, (320, int(320 * H / W))), cv2.COLOR_BGR2GRAY).astype(np.float32)
        if prev is not None: (dx, dy), _ = cv2.phaseCorrelate(prev, g); cam += np.array([dx, dy]) * (W / 320)   # camera/drone drift
        prev = g; dets = det.detect(frame, a.conf, WATCH["vehicle"] if a.watch != "any" else None)
        stopped, new = trk.update(dets, t, W, tuple(cam))
        for x1, y1, x2, y2, k, s in dets: cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 200, 0), 2)
        for dur, (x1, y1, x2, y2) in stopped:
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 4); cv2.putText(frame, f"STOPPED {dur:.0f}s", (int(x1), max(30, int(y1) - 10)), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 255), 3)
        for dur, _ in new:
            reported = True; os.makedirs("snapshots", exist_ok=True); img = f"snapshots/{int(time.time())}_stop.jpg"; cv2.imwrite(img, frame)
            emit(dict(camera="VIDEO-FILE", site=a.site, object="vehicle", still_sec=dur, hazmat=int(a.hazmat), traffic=min(1, len(dets) / 12), image=img, heartbeat_sec=None), a.server, a.token)
            print(f"abnormal stop: still for {dur:.0f}s -> event sent", flush=True)
        if out: out.write(frame)
    if out: out.release()
    print("done" + ("" if reported else ": no abnormal stop found"))

if __name__ == "__main__": main()
