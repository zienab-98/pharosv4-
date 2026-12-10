"""Optional LLM reviewer with TOOL CALLING and rule guardrails (enable with PHAROS_LLM=1 + ANTHROPIC_API_KEY).
Guardrails: the rules' severity is the floor. The model may raise it by at most 1 (never lower), and its text is
labelled with the rule reasons, which are always kept. Any failure falls back to the rule-based alert."""
import os, json, time, urllib.request

MODEL = os.environ.get("PHAROS_LLM_MODEL", "claude-sonnet-5-5")
SYSTEM = ("You review road-hazard alerts for traffic and civil defense. Use tools to check context, then call "
          "propose_severity only if context clearly justifies a HIGHER level, and always call write_alert last with a "
          "2-sentence urgent message in Arabic then English. Use only facts from the event and tool results; invent nothing.")
TOOLS = [
 {"name": "get_open_alerts", "description": "Alerts already raised at a location.", "input_schema": {"type": "object", "properties": {"location": {"type": "string"}}, "required": ["location"]}},
 {"name": "get_recent_events", "description": "Events at a location in the last N minutes.", "input_schema": {"type": "object", "properties": {"location": {"type": "string"}, "minutes": {"type": "number"}}, "required": ["location"]}},
 {"name": "propose_severity", "description": "Propose a higher severity (1-5) with a reason. The system caps the raise at +1.", "input_schema": {"type": "object", "properties": {"severity": {"type": "integer"}, "reason": {"type": "string"}}, "required": ["severity", "reason"]}},
 {"name": "write_alert", "description": "Final alert text. Ends the review.", "input_schema": {"type": "object", "properties": {"message": {"type": "string"}}, "required": ["message"]}},
]

def _post(body):
    req = urllib.request.Request("https://api.anthropic.com/v1/messages", json.dumps(body).encode(),
        {"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01", "content-type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=20))

class LLMReviewer:
    def __init__(self, post=None, max_turns=4): self.post, self.max_turns = post or _post, max_turns

    def review(self, c, ev, sev, why):
        """-> (severity, message or None, reasons). Never raises."""
        state = {"sev": None, "why": None, "msg": None}
        def run(name, a):
            if name == "get_open_alerts":
                return [dict(r) for r in c.execute("SELECT a.id,a.severity,a.status,a.message FROM alerts a JOIN events e ON e.id=a.event_id WHERE e.location=? ORDER BY a.id DESC LIMIT 5", (a["location"],))]
            if name == "get_recent_events":
                since = time.time() - 60 * float(a.get("minutes", 10))
                return [dict(r) for r in c.execute("SELECT type,hazmat,stopped_sec,smoke,density,source FROM events WHERE location=? AND ts>=? ORDER BY id DESC LIMIT 10", (a["location"], since))]
            if name == "propose_severity": state["sev"], state["why"] = int(a["severity"]), str(a["reason"])[:200]; return "recorded (capped at +1 by the system)"
            if name == "write_alert": state["msg"] = str(a["message"])[:600]; return "sent"
            return "unknown tool"
        try:
            facts = {k: ev[k] for k in ("location", "type", "hazmat", "stopped_sec", "smoke", "density", "source")}
            msgs = [{"role": "user", "content": f"Event: {json.dumps(facts)}\nRule severity: {sev}/5\nRule reasons: {'; '.join(why)}"}]
            for _ in range(self.max_turns):
                r = self.post({"model": MODEL, "max_tokens": 600, "system": SYSTEM, "tools": TOOLS, "messages": msgs})
                uses = [b for b in r.get("content", []) if b.get("type") == "tool_use"]
                if not uses: break
                msgs.append({"role": "assistant", "content": r["content"]})
                msgs.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": b["id"], "content": json.dumps(run(b["name"], b["input"]), default=str)} for b in uses]})
                if state["msg"]: break
            final, why = sev, list(why)
            if state["sev"] is not None and state["sev"] > sev:
                final = min(5, sev + 1, state["sev"]); why.append(f"LLM review raised severity {sev}->{final}: {state['why']}")
            return final, state["msg"], why
        except Exception as e:
            return sev, None, list(why) + [f"LLM review unavailable ({e.__class__.__name__}); rules only"]
