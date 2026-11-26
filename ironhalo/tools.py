"""The agent's tools, and the safety guardrails around them.

The agent (Gemini or the offline policy) can only see and affect the world through
these six functions. The guardrails are enforced HERE, in ordinary code, so a wrong
or manipulated model answer cannot get around them:

  * the agent cannot issue or cancel a STOP: only the fast rules stop the machine;
  * a STOPPED machine resumes only after a human supervisor approves on the dashboard;
  * resuming is refused while any worker is inside the caution zone;
  * the agent cannot slow down a machine that is already stopped;
  * the same alert to the same person within 2 s is suppressed (no alarm spam);
  * bad arguments (unknown target or severity) are refused, not guessed.
"""
from __future__ import annotations

import functools
import time
from collections import deque

from .bus import Topics
from .risk import slope
from .store import Store

TARGETS = ("operator", "worker", "supervisor")
SEVERITIES = ("info", "warning", "critical")
OK = ("sent", "filed", "resumed", "waiting_for_human_approval")


class ToolBox:
    def __init__(self, bus, store: Store, topics: Topics, risk_cfg: dict):
        self.bus, self.store, self.topics, self.c = bus, store, topics, risk_cfg
        self.telemetry: deque = deque(maxlen=3000)
        self.machine_state = "RUNNING"
        self.run_id = ""
        self.event: dict = {}
        self.calls: list[dict] = []
        self._last_alert: dict[tuple, float] = {}

    # ---------------- bookkeeping (not visible to the model) ----------------
    def begin(self, event: dict):
        self.event, self.calls = event, []
        self.run_id = event.get("run_id", self.run_id)

    def record(self, name: str, args: dict, result: dict) -> dict:
        self.calls.append({"tool": name, "args": args, "result": result})
        return result

    def exposed(self) -> list:
        """The functions handed to the LLM. Each call is recorded for the decision log."""
        out = []
        for fn in (self.get_track_history, self.get_zone_state, self.send_alert,
                   self.request_slowdown, self.create_incident_report, self.request_resume):
            @functools.wraps(fn)
            def wrapper(*args, _fn=fn, **kwargs):
                return self.record(_fn.__name__, kwargs or ({"args": list(args)} if args else {}), _fn(*args, **kwargs))
            out.append(wrapper)
        return out

    def _rows(self, live: bool = False) -> list[dict]:
        """This run's telemetry. The agent investigates the scene as it was at the event
        (it may answer seconds later); guardrails use the newest data (live=True)."""
        rows = [r for r in self.telemetry if r["run_id"] == self.run_id]
        if not live and self.event.get("t") is not None:
            rows = [r for r in rows if r["t"] <= self.event["t"] + 1e-6]
        return rows

    def _workers_now(self, live: bool) -> dict[int, dict]:
        """Each worker's newest sample against their nearest machine."""
        rows = self._rows(live)
        if not rows:
            return {}
        t_now, out = rows[-1]["t"], {}
        for r in rows:
            if t_now - r["t"] > 1.0:
                continue
            cur = out.get(r["person_id"])
            if cur is None or r["t"] > cur["t"] or (r["t"] == cur["t"] and r["distance_m"] < cur["distance_m"]):
                out[r["person_id"]] = r
        return out

    def _nearest_now(self, live: bool) -> float | None:
        w = self._workers_now(live)
        return min(r["distance_m"] for r in w.values()) if w else None

    # ---------------- sensing tools ----------------
    def get_track_history(self, person_id: int, seconds: float = 3.0) -> dict:
        """How one tracked worker has been moving relative to the nearest machine over the
        last few seconds: distance samples (metres, oldest first), closing speed (m/s,
        positive = getting closer), trend ('approaching', 'receding', 'steady' or 'unknown'),
        and predicted_closest_m: how close they will get in the next 5 s if they keep walking
        the same way. Use it to tell a worker heading at the machine from one passing by."""
        rows = [r for r in self._rows() if r["person_id"] == person_id]
        if not rows:
            return {"found": False, "trend": "unknown"}
        t_end = rows[-1]["t"]
        nearest: dict[float, dict] = {}
        for r in rows:
            if t_end - r["t"] <= seconds and (r["t"] not in nearest or r["distance_m"] < nearest[r["t"]]["distance_m"]):
                nearest[r["t"]] = r
        samples = [nearest[t] for t in sorted(nearest)]
        last = samples[-1]
        if len(samples) >= 3:
            closing = -slope([(r["t"], r["distance_m"]) for r in samples[-10:]])
            trend = ("approaching" if closing >= self.c["min_closing_mps"]
                     else "receding" if closing <= -self.c["min_closing_mps"] else "steady")
        else:
            closing, trend = 0.0, "unknown"
        step = max(1, len(samples) // 8)
        return {"found": True, "trend": trend, "closing_speed_mps": round(closing, 2),
                "distance_now_m": last["distance_m"], "predicted_closest_m": last["predicted_min_m"],
                "time_to_collision_s": last["ttc_s"],
                "samples": [{"t": r["t"], "distance_m": r["distance_m"]} for r in samples[::step]]}

    def get_zone_state(self) -> dict:
        """Machine state (RUNNING, SLOWED or STOPPED) and every visible worker's distance,
        with counts of workers inside the danger zone and the caution zone."""
        w = self._workers_now(live=False)
        dists = [r["distance_m"] for r in w.values()]
        return {"machine_state": self.machine_state,
                "danger_zone_m": self.c["danger_m"], "caution_zone_m": self.c["caution_m"],
                "workers_in_danger_zone": sum(d <= self.c["danger_m"] for d in dists),
                "workers_in_caution_zone": sum(self.c["danger_m"] < d <= self.c["caution_m"] for d in dists),
                "workers": [{"person_id": pid, "distance_m": r["distance_m"],
                             "predicted_closest_m": r["predicted_min_m"]} for pid, r in sorted(w.items())]}

    # ---------------- acting tools ----------------
    def send_alert(self, target: str, severity: str, message: str) -> dict:
        """Send a short alert. target: 'operator', 'worker' or 'supervisor'.
        severity: 'info', 'warning' or 'critical'. Keep the message under 20 words."""
        if target not in TARGETS or severity not in SEVERITIES:
            return {"status": "refused", "reason": f"target must be one of {list(TARGETS)}, "
                                                   f"severity one of {list(SEVERITIES)}"}
        now = time.time()
        if now - self._last_alert.get((target, severity), 0.0) < 2.0:
            return {"status": "suppressed", "reason": "same alert sent less than 2 s ago"}
        self._last_alert[(target, severity)] = now
        row = dict(run_id=self.run_id, event_id=self.event.get("id", ""), target=target,
                   severity=severity, message=str(message)[:200])
        self.store.insert("alerts", **row)
        self.bus.publish(self.topics.alerts, row)
        return {"status": "sent"}

    def request_slowdown(self, reason: str) -> dict:
        """Ask the machine to run at reduced speed (not a stop). For a worker who is really
        heading towards the machine but not yet critically close."""
        if self.machine_state != "RUNNING":
            return {"status": "refused", "reason": f"machine is already {self.machine_state}"}
        self.bus.publish(self.topics.commands, {"cmd": "SLOW", "source": "agent",
                                                "reason": str(reason)[:200], "run_id": self.run_id})
        self.machine_state = "SLOWED"
        return {"status": "sent"}

    def create_incident_report(self, summary: str, severity: str) -> dict:
        """File an incident report for the safety log. severity: 'info', 'warning' or
        'critical'. Say what happened, the distances, and what was done."""
        if severity not in SEVERITIES:
            return {"status": "refused", "reason": f"severity must be one of {list(SEVERITIES)}"}
        row = dict(run_id=self.run_id, event_id=self.event.get("id", ""), severity=severity,
                   summary=str(summary)[:800])
        self.store.insert("incidents", **row)
        self.bus.publish(self.topics.incidents, row)
        return {"status": "filed"}

    def request_resume(self, reason: str) -> dict:
        """Ask for the machine to work normally again after it was slowed or stopped.
        A SLOWED machine resumes at once. A STOPPED machine needs a human supervisor's
        approval. Refused while any worker is inside the caution zone."""
        near = self._nearest_now(live=True)
        if near is not None and near <= self.c["caution_m"]:
            return {"status": "refused", "reason": f"a worker is still {near} m away (inside the caution zone)"}
        if self.machine_state == "RUNNING":
            return {"status": "refused", "reason": "machine is already running"}
        if self.machine_state == "SLOWED":
            self.bus.publish(self.topics.commands, {"cmd": "RESUME", "source": "agent",
                                                    "reason": str(reason)[:200], "run_id": self.run_id})
            self.machine_state = "RUNNING"
            return {"status": "resumed"}
        row = dict(run_id=self.run_id, event_id=self.event.get("id", ""), request="RESUME",
                   reason=str(reason)[:200], status="pending")
        approval_id = self.store.insert("approvals", **row)
        self.bus.publish(self.topics.approval_request, {**row, "approval_id": approval_id})
        return {"status": "waiting_for_human_approval", "approval_id": approval_id}
