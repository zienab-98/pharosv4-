"""Adapters: every source speaks its own format; each adapter translates it into ONE unified event.
Thresholds are DEMO assumptions, to be tuned with the responsible authorities."""
import json, math, time
from common import LOCATIONS, add_event, touch_source
SPEED_LIMIT = 90   # km/h
ZONE_M = 400       # geofence radius around each bridge, meters
GAS_PPM = 300      # fuel-vapor alarm level
TILT_DEG = 60      # tilt that means rollover
IMPACT_G = 4
STOP_SEC = 8       # camera: object still this long
HAZ = {"fuel", "gas", "chemical"}

def _f(m, k, default=None):
    v = m.get(k, default)
    if v is None: raise ValueError(f"missing field: {k}")
    return float(v)

def _site(name):
    if name not in LOCATIONS: raise ValueError(f"unknown site: {name}")
    return name

def _near(lat, lon):
    best = None
    for name, (la, lo) in LOCATIONS.items():
        d = math.hypot((lat - la) * 111_000, (lon - lo) * 111_000 * math.cos(math.radians(la)))
        if d <= ZONE_M and (best is None or d < best[1]): best = (name, d)
    return best[0] if best else None

def gps(m):      # tanker GPS tracker: geofence + speed
    site = _near(_f(m, "lat"), _f(m, "lon"))
    if not site: return None                      # outside any danger zone: ignore
    haz = m.get("cargo") in HAZ
    t = "speeding" if _f(m, "speed_kmh", 0) > SPEED_LIMIT else ("hazmat_truck" if haz else "congestion")
    return dict(location=site, type=t, hazmat=haz, density=_f(m, "traffic", .6))

def tilt(m):     # tilt/accelerometer on the tanker: rollover or violent impact
    if _f(m, "tilt_deg", 0) < TILT_DEG and _f(m, "accel_g", 0) < IMPACT_G: return None
    site = _near(_f(m, "lat"), _f(m, "lon")) if "lat" in m and "lon" in m else None
    site = site or (_site(m["site"]) if m.get("site") else None)
    return dict(location=site, type="rollover", hazmat=m.get("cargo") in HAZ, density=_f(m, "traffic", .8)) if site else None

def gas(m):      # fuel-vapor sensor near a bridge
    if _f(m, "ppm") < GAS_PPM: return None
    return dict(location=_site(m["site"]), type="leak", hazmat=1, density=_f(m, "traffic", .7))

def camera(m):   # camera + vision model: object standing still
    if _f(m, "still_sec") < STOP_SEC: return None
    return dict(location=_site(m["site"]), type="abnormal_stop", hazmat=bool(m.get("hazmat", 0)),
                stopped_sec=_f(m, "still_sec"), density=_f(m, "traffic", .6), image=m.get("image"))

ADAPTERS = {"gps": gps, "tilt": tilt, "gas": gas, "camera": camera}

def ingest(c, kind, msg):
    """Raw message -> adapter -> unified event. Bad messages are logged as 'invalid', never crash the pipeline."""
    if kind not in ADAPTERS: raise ValueError(f"unknown source kind: {kind}")
    raw = json.dumps(msg, ensure_ascii=False)
    try: ev, res = ADAPTERS[kind](msg), None
    except (ValueError, KeyError, TypeError, AttributeError) as e: ev, res = None, f"invalid ({e})"
    dev = str(msg.get("device") or msg.get("sensor") or msg.get("camera") or kind) if isinstance(msg, dict) else kind
    touch_source(c, f"{kind}:{dev}", kind, msg.get("heartbeat_sec") if isinstance(msg, dict) else None)
    c.execute("INSERT INTO feed(ts,source,raw,result) VALUES(?,?,?,?)", (time.time(), kind, raw, ev["type"] if ev else (res or "ignored")))
    c.commit()
    if ev: add_event(c, source=kind, raw=raw, **ev)
    return ev
