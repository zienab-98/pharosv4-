"""Demo scenarios (simulated sources). Used by the dashboard buttons; also: python scenarios.py NAME"""
import sys, time
from common import conn, add_event
from adapters import ingest
W, R, M, T = "Warraq Ring Road Bridge", "Rod El Farag Axis Bridge", "Maadi Ring Road Ramp", "6th October Bridge"
TANKER = dict(device="TANKER-117", cargo="fuel")
# (delay_s, kind, payload): kind "event" writes a unified event directly; other kinds go through their adapter
SC = {
 "warraq":   [(0, "event", dict(location=W, type="speeding", density=.8)), (5, "event", dict(location=W, type="rollover", hazmat=1, density=.9)),
              (8, "event", dict(location=W, type="fire", hazmat=1, smoke=1, density=.9))],
 "hazmat":   [(0, "event", dict(location=W, type="hazmat_truck", hazmat=1, density=.6)), (4, "event", dict(location=W, type="abnormal_stop", hazmat=1, stopped_sec=25, density=.75)),
              (8, "event", dict(location=W, type="smoke", hazmat=1, stopped_sec=40, smoke=1, density=.9))],
 "smoke":    [(0, "event", dict(location=R, type="smoke", smoke=1, density=.5))],
 "encroach": [(0, "event", dict(location=M, type="encroachment", density=.2))],
 "normal":   [(0, "event", dict(location=T, type="congestion", density=.4))],
 "journey":  [(0, "gps", dict(**TANKER, lat=30.1500, lon=31.2500, speed_kmh=95, traffic=.5)),     # far from any bridge: ignored
              (3, "gps", dict(**TANKER, lat=30.1018, lon=31.2110, speed_kmh=108, traffic=.6)),
              (6, "tilt", dict(**TANKER, lat=30.1016, lon=31.2109, tilt_deg=82, accel_g=6.1, traffic=.9)),
              (9, "gas", dict(sensor="GAS-WRQ-02", site=W, ppm=900, traffic=.9))],
 "gps":      [(0, "gps", dict(**TANKER, lat=30.1018, lon=31.2110, speed_kmh=108, traffic=.6))],
 "tilt":     [(0, "tilt", dict(**TANKER, lat=30.1016, lon=31.2109, tilt_deg=82, accel_g=6.1, traffic=.9))],
 "gas":      [(0, "gas", dict(sensor="GAS-WRQ-02", site=W, ppm=900, traffic=.8))],
 "camera":   [(0, "camera", dict(camera="CAM-12", site=W, object="truck", still_sec=30, hazmat=1, traffic=.7))],
 "silent":   [(0, "gas", dict(sensor="GAS-WRQ-02", site=W, ppm=40, traffic=.3, heartbeat_sec=5))],   # below threshold, but promises a heartbeat then goes silent
}

def run(name, c=None, log=print):
    c = c or conn(); t0 = time.time()
    for d, kind, msg in SC[name]:
        time.sleep(max(0, d - (time.time() - t0)))
        if kind == "event": add_event(c, **msg); log(f"event: {msg['type']} @ {msg['location']}")
        else:
            ev = ingest(c, kind, msg); log(f"[{kind}] raw -> {ev['type'] if ev else 'ignored (outside danger zone / below threshold)'}")

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in SC: sys.exit("usage: python scenarios.py {" + "|".join(SC) + "}")
    run(sys.argv[1])
