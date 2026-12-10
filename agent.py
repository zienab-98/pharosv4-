"""Pharos agents: Risk Agent (rules, auditable) + Alert Agent + Escalation Agent + source watchdog.
Rules decide severity. An optional LLM reviewer (llm_agent.py) may only RAISE it by 1 and write the text."""
import os, time, json, urllib.request, datetime, threading
from common import add_event

ESCALATE_AFTER = float(os.environ.get("ESCALATE_AFTER", 60))   # seconds without operator response
MERGE_SEC = float(os.environ.get("MERGE_SEC", 45))             # same place + same type inside this window = one incident
SOURCE_GRACE = 3                                               # a source is "down" after GRACE x its expected interval
RESTRICTED_HOURS = (6, 22)   # DEMO ASSUMPTION: heavy trucks restricted on bridges in these hours (Cairo time)
try:
    from zoneinfo import ZoneInfo; TZ = ZoneInfo("Africa/Cairo")
except Exception:            # no tz database: fixed UTC+2 fallback
    TZ = datetime.timezone(datetime.timedelta(hours=2))
BASE = {"leak": 3, "speeding": 2, "rollover": 3, "hazmat_truck": 2, "abnormal_stop": 2, "smoke": 3, "fire": 4,
        "encroachment": 1, "congestion": 1, "source_down": 2}
VEHICLE = {"hazmat_truck", "abnormal_stop", "speeding", "rollover"}
RECIPIENTS = {5: ["Traffic", "Civil Defense", "Ambulance"], 4: ["Traffic", "Civil Defense", "Ambulance"],
              3: ["Traffic", "Civil Defense"], 2: ["Traffic"], 1: []}

# ---------- Risk Agent ----------
def assess(ev):
    sev, why = BASE.get(ev["type"], 1), [f"event type: {ev['type']}"]
    hour = datetime.datetime.fromtimestamp(ev["ts"], TZ).hour
    if ev["hazmat"]:
        sev += 1; why.append("hazardous cargo detected")
        if ev["type"] in VEHICLE and RESTRICTED_HOURS[0] <= hour < RESTRICTED_HOURS[1]:
            sev += 1; why.append("heavy hazmat vehicle in restricted hours")
    if ev["stopped_sec"] >= 15: sev += 1; why.append(f"stopped for {int(ev['stopped_sec'])}s on a bridge")
    if ev["smoke"]: sev += 2; why.append("smoke/fire signs")
    if ev["density"] >= 0.7: sev += 1; why.append("heavy traffic: hard for responders to reach")
    return max(1, min(5, sev)), why

# ---------- Alert Agent ----------
def template_message(ev, sev, why):
    return f"[PHAROS ALERT {sev}/5] {ev['location']}: {ev['type'].replace('_', ' ')}. " + "; ".join(why) + "."

def send_alert(msg, recipients):
    print(f"\n>>> ALERT to {', '.join(recipients)}\n{msg}\n", flush=True)
    tok, chat = os.environ.get("TELEGRAM_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if tok and chat:
        def go():
            try:
                urllib.request.urlopen(urllib.request.Request(f"https://api.telegram.org/bot{tok}/sendMessage",
                    json.dumps({"chat_id": chat, "text": msg}).encode(), {"content-type": "application/json"}), timeout=10)
            except Exception as e: print("telegram failed:", e, flush=True)
        threading.Thread(target=go, daemon=True).start()

def _open_dup(c, ev, now):
    """An alert for the same place + type inside the merge window -> this event is the same incident."""
    return c.execute("SELECT a.id FROM alerts a JOIN events e ON e.id=a.event_id WHERE e.location=? AND e.type=? "
                     "AND ? - a.last_ts <= ? ORDER BY a.id DESC LIMIT 1", (ev["location"], ev["type"], now, MERGE_SEC)).fetchone()

def check_sources(c, now):
    """Source watchdog: a source that promised a heartbeat and went silent is itself a hazard (blind spot)."""
    for s in c.execute("SELECT * FROM sources WHERE interval IS NOT NULL AND status='ok' AND ? - last_seen > ? * interval", (now, SOURCE_GRACE)).fetchall():
        c.execute("UPDATE sources SET status='down' WHERE name=?", (s["name"],))
        add_event(c, "System", "source_down", source=s["name"], ts=now,
                  raw=json.dumps({"silent_for_s": int(now - s["last_seen"]), "expected_every_s": s["interval"]}))

# ---------- Orchestrator ----------
def step(c, now=None, llm=None):
    now = now or time.time()
    check_sources(c, now)
    for ev in c.execute("SELECT * FROM events WHERE processed=0 ORDER BY id").fetchall():
        sev, why = assess(ev); why.insert(0, f"source: {ev['source']}")
        if ev["type"] == "source_down":
            info = json.loads(ev["raw"] or "{}"); why.append(f"silent for {info.get('silent_for_s', '?')}s (expected every {info.get('expected_every_s', '?')}s)")
        dup = _open_dup(c, ev, now)
        if dup:
            c.execute("UPDATE alerts SET count=count+1, last_ts=? WHERE id=?", (now, dup["id"]))
        else:
            msg = None
            if llm and ev["type"] != "source_down":
                sev, msg, why = llm.review(c, ev, sev, why)
            rec = ["Maintenance"] if ev["type"] == "source_down" else RECIPIENTS[sev]
            if rec:
                msg = msg or template_message(ev, sev, why); send_alert(msg, rec)
                c.execute("INSERT INTO alerts(event_id,ts,severity,recipients,message,reasons,status,count,last_ts) VALUES(?,?,?,?,?,?,?,1,?)",
                          (ev["id"], now, sev, ", ".join(rec), msg, "; ".join(why), "sent", now))
        c.execute("UPDATE events SET processed=1 WHERE id=?", (ev["id"],))
    # Escalation Agent: serious alert, nobody answered in time -> duty supervisor
    for a in c.execute("SELECT * FROM alerts WHERE status='sent' AND severity>=3 AND ? - ts > ?", (now, ESCALATE_AFTER)).fetchall():
        send_alert(f"[ESCALATION] No response to alert #{a['id']} after {int(ESCALATE_AFTER)}s. Notifying duty supervisor.", ["Duty Supervisor"])
        c.execute("UPDATE alerts SET status='escalated', escalated=1 WHERE id=?", (a["id"],))
    c.commit()

def run_forever(make_conn, llm=None, period=1.0):
    c = make_conn(); print("Pharos agent running...", flush=True)
    while True:
        try: step(c, llm=llm)
        except Exception as e: print("agent step failed:", repr(e), flush=True)
        time.sleep(period)
