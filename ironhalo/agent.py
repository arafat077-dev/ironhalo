"""The slow-path agent: reads a safety event, investigates with tools, decides what to do.

Two "brains" share the same tools and the same decision format:
  GeminiAgent   Gemini with function calling: the real agentic AI. It chooses which
                tools to call, reads their answers, and explains its decision.
  OfflinePolicy Fixed if/else rules making the same tool calls. Used when there is no
                API key, in tests and evaluation (repeatable, no internet), and as a
                safety net if the Gemini call fails. The dashboard always shows which
                brain decided: "gemini", "offline" or "offline-fallback".

The emergency stop is NOT the agent's job: the fast rules already did it. The agent
judges, informs, reports and asks a human when needed.
"""
from __future__ import annotations

import os
import re
import time

from .tools import OK, ToolBox

READ_ONLY = {"get_track_history", "get_zone_state"}

SYSTEM_PROMPT = """You are the safety agent of a machinery collision-prevention system on a \
construction site. A fast rule engine watches the camera and has just reported a change of risk \
level. If a STOP was needed, the rules already stopped the machine; you are the slower reasoning layer.

Decide what, if anything, to do about this event, using your tools.
1. Investigate first: call get_track_history for the worker in the event, and get_zone_state.
2. A worker is "heading in" if their predicted_closest_m is within the danger zone (5 m) AND their
   trend is "approaching". Someone walking past at 8 m is NOT heading in, even if the distance
   is currently shrinking.
3. Act:
   - CAUTION: if heading in, send_alert(operator, info). Otherwise do nothing.
   - DANGER: send_alert(operator, warning). If heading in, also send_alert(worker, warning) and
     request_slowdown. If not heading in (standing still, leaving), the operator alert is enough.
   - CRITICAL: send_alert(operator, critical), send_alert(worker, critical), and
     create_incident_report(severity critical) with the distances and what happened.
   - SAFE: if the machine is SLOWED or STOPPED, call request_resume. Otherwise do nothing.
4. Doing nothing is a correct decision when nobody is heading in. Never send alerts "just in case".
5. You cannot stop the machine or cancel a stop. If a tool refuses, accept it.
6. Be economical: call get_track_history and get_zone_state together in your first turn, then all
   the action tools you need together in your second turn.
Finish with one or two plain sentences explaining your decision, citing the numbers you used."""


def derive_action(calls: list[dict]) -> str:
    """One label for the decision, from the tools that actually took effect."""
    done = {c["tool"] for c in calls if c["result"].get("status") in OK}
    for tool, label in (("create_incident_report", "REPORT_INCIDENT"), ("request_resume", "REQUEST_RESUME"),
                        ("request_slowdown", "SLOW_DOWN"), ("send_alert", "ALERT")):
        if tool in done:
            return label
    return "NO_ACTION"


class OfflinePolicy:
    name = "offline"

    def decide(self, event: dict, tools: ToolBox) -> str:
        level, pid = event["level"], event.get("person_id")

        def call(name, **kw):
            return tools.record(name, kw, getattr(tools, name)(**kw))

        hist = call("get_track_history", person_id=pid) if pid is not None else {"found": False, "trend": "unknown"}
        zone = call("get_zone_state")
        trend = hist.get("trend", "unknown")
        dist = hist.get("distance_now_m", event.get("distance_m"))
        pred = hist.get("predicted_closest_m", dist)
        heading_in = trend == "approaching" and pred is not None and pred <= tools.c["danger_m"]
        motion = {"approaching": f"approaching at {hist.get('closing_speed_mps')} m/s",
                  "receding": "moving away", "steady": "not moving towards it",
                  "unknown": "not yet showing a direction"}[trend]
        path = f"predicted closest {pred} m" if pred is not None else "no path prediction"

        if level == "CAUTION":
            if heading_in:
                call("send_alert", target="operator", severity="info",
                     message=f"Worker {pid} heading towards the machine, {dist} m away.")
                return f"Worker {pid} is {dist} m away, {motion}, {path}: heading in, so I informed the operator."
            return f"Worker {pid} is {dist} m away, {motion}, {path}: not heading in, so I stay silent."
        if level == "DANGER":
            call("send_alert", target="operator", severity="warning",
                 message=f"Worker {pid} in danger zone, {dist} m from machine.")
            if heading_in:
                call("send_alert", target="worker", severity="warning", message="Keep clear of the machine!")
                call("request_slowdown", reason=f"worker {pid} heading in: {dist} m, {path}")
                return (f"Worker {pid} is {dist} m away, {motion}, {path}: warned operator and worker "
                        "and slowed the machine.")
            return f"Worker {pid} is {dist} m away but {motion} ({path}): alerted the operator only, no slowdown."
        if level == "CRITICAL":
            call("send_alert", target="operator", severity="critical", message="STOP: worker too close to machine.")
            call("send_alert", target="worker", severity="critical", message="Move away from the machine now!")
            call("create_incident_report", severity="critical",
                 summary=(f"Emergency stop. Worker {pid} at {event.get('distance_m')} m from machine "
                          f"{event.get('machine_id')}, time-to-collision {event.get('ttc_s')} s, {motion}. "
                          f"Machine was {zone['machine_state']}; stopped by the fast safety rules. "
                          "Operator and worker alerted."))
            return f"Emergency stop at {dist} m: alerted operator and worker and filed an incident report."
        # SAFE
        if zone["machine_state"] in ("SLOWED", "STOPPED"):
            r = call("request_resume", reason="all workers clear of the caution zone")
            if r["status"] == "waiting_for_human_approval":
                return "Area is clear and the machine is stopped, so I asked the supervisor to approve resuming."
            if r["status"] == "resumed":
                return "Area is clear and the machine was only slowed, so I resumed normal speed."
            return f"Area looks clear but resuming was refused: {r.get('reason')}."
        return "Risk is back to safe and the machine is running: nothing to do."


class GeminiAgent:
    """Gemini with function calling. `models` is a preference list: if one model hits its
    rate limit (HTTP 429, common on the free tier) the next one is tried, and the limited
    model rests until Google says it may be used again."""
    name = "gemini"

    def __init__(self, models, timeout_s: float = 20, api_key: str | None = None):
        from google import genai
        from google.genai import types

        self.types = types
        self.models = [models] if isinstance(models, str) else list(models)
        self.model = self.models[0]
        self._rest_until: dict[str, float] = {}
        self.client = genai.Client(api_key=api_key or os.environ["GEMINI_API_KEY"],
                                   http_options=types.HttpOptions(timeout=int(timeout_s * 1000)))

    def decide(self, event: dict, tools: ToolBox) -> str:
        prompt = (f"Safety event: risk level {event['previous']} -> {event['level']}; "
                  f"fast-rule action {event['action']}; worker id {event.get('person_id')}; "
                  f"machine id {event.get('machine_id')}; distance {event.get('distance_m')} m; "
                  f"time-to-collision {event.get('ttc_s')} s; video time {event['t']} s.\n"
                  "Investigate, then decide.")
        config = self.types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT, temperature=0.1,
                                                  tools=tools.exposed())
        last = None
        for m in self.models:
            if self._rest_until.get(m, 0) > time.time():
                continue
            try:
                resp = self.client.models.generate_content(model=m, contents=prompt, config=config)
                self.model = m
                return (resp.text or "").strip() or "(no explanation returned)"
            except Exception as e:                      # noqa: BLE001
                code = getattr(e, "code", None)
                acted = any(c["tool"] not in READ_ONLY for c in tools.calls)
                if code not in (404, 429) or acted:     # other errors, or it already acted: stop here
                    raise
                last = e
                self._rest_until[m] = time.time() + ((retry_delay(e) or 60) if code == 429 else 1e9)
        raise last or RuntimeError("all Gemini models are resting after rate limits")


def load_dotenv(path: str = ".env"):
    """Read KEY=VALUE lines from a local .env file, so the API key is never typed into
    the terminal or committed to GitHub (.env is git-ignored)."""
    try:
        for line in open(path, encoding="utf-8"):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip("\"'"))
    except OSError:
        pass


def make_agent(cfg: dict):
    load_dotenv()
    a = cfg.get("agent", {})
    mode, key = a.get("mode", "auto"), os.environ.get("GEMINI_API_KEY", "")
    if mode == "offline" or (mode == "auto" and (not key or key.startswith("paste"))):
        if mode == "auto":
            print("[agent] No GEMINI_API_KEY: using the OFFLINE policy. Put your key in .env to use Gemini.")
        return OfflinePolicy()
    models = [a.get("model", "gemini-flash-lite-latest")] + list(a.get("fallback_models") or [])
    return GeminiAgent(list(dict.fromkeys(models)), a.get("timeout_s", 20))


def _error_details(e: Exception) -> list:
    d = getattr(e, "details", None)
    if isinstance(d, dict):
        d = d.get("error", d).get("details", [])
    return d if isinstance(d, list) else []


def retry_delay(e: Exception) -> float | None:
    """Seconds Google asks us to wait after a 429, if it says."""
    for item in _error_details(e):
        if isinstance(item, dict) and "retryDelay" in item:
            m = re.match(r"([\d.]+)s", str(item["retryDelay"]))
            if m:
                return float(m.group(1))
    return None


def quota_name(e: Exception) -> str | None:
    """Which limit was hit, e.g. 'per minute' or 'per day'."""
    for item in _error_details(e):
        for v in (item.get("violations") or []) if isinstance(item, dict) else []:
            q = str(v.get("quotaId", ""))
            if q:
                return "per-day limit" if "PerDay" in q else "per-minute limit" if "PerMinute" in q else q
    return None


def explain_error(e: Exception) -> str:
    """A short, readable reason, e.g. 'ClientError 429 RESOURCE_EXHAUSTED (per-minute limit,
    retry in 41s)'. Google's error messages never contain the API key, so this is safe to log."""
    code, status = getattr(e, "code", None), getattr(e, "status", None)
    head = " ".join(str(x) for x in (type(e).__name__, code, status) if x)
    extra = [x for x in (quota_name(e), f"retry in {retry_delay(e):.0f}s" if retry_delay(e) else None) if x]
    if extra:
        return f"{head} ({', '.join(extra)})"
    msg = " ".join(str(getattr(e, "message", None) or e).split())
    return f"{head}: {msg[:160]}" if msg else head


def run_agent(agent, event: dict, tools: ToolBox) -> dict:
    """One decision. If the Gemini call fails, the offline policy decides instead."""
    tools.begin(event)
    t0, source, note = time.perf_counter(), agent.name, ""
    if event["level"] == "SAFE" and tools.machine_state == "RUNNING":
        # Triage: all clear and the machine is running, so there is nothing to decide.
        # Skipping the LLM here saves a call (and free-tier quota) without losing anything.
        return {"run_id": event.get("run_id", ""), "event_id": event.get("id", ""), "level": "SAFE",
                "action": "NO_ACTION", "tools": [], "source": "triage", "latency_ms": 0.0,
                "reasoning": "Risk is back to safe and the machine is running: nothing to decide, "
                             "so the AI was not called."}
    try:
        reasoning = agent.decide(event, tools)
    except Exception as e:                     # network down, quota, malformed reply...
        if isinstance(agent, OfflinePolicy):
            raise
        source, note = "offline-fallback", f" (Gemini call failed: {explain_error(e)})"
        reasoning = OfflinePolicy().decide(event, tools)   # earlier successful calls stay in the log
    return {"run_id": event.get("run_id", ""), "event_id": event.get("id", ""), "level": event["level"],
            "action": derive_action(tools.calls), "reasoning": reasoning + note, "tools": tools.calls,
            "source": source, "latency_ms": round((time.perf_counter() - t0) * 1000, 1)}
