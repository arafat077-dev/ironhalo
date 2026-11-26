"""The services that live on the message bus.

  MachineSim    the simulated excavator. Obeys STOP / SLOW / RESUME, logs each command
                with its end-to-end latency, publishes its state (retained).
  AgentService  subscribes to events and telemetry, runs the agent on each event in a
                worker thread (so a slow LLM never blocks the bus), stores everything,
                and carries out the supervisor's approve / deny.
"""
from __future__ import annotations

import json
import queue
import threading
import time

from .agent import make_agent, run_agent
from .bus import Topics
from .store import Store
from .tools import ToolBox

NEW_STATE = {"STOP": "STOPPED", "SLOW": "SLOWED", "RESUME": "RUNNING", "RESET": "RUNNING"}


class MachineSim:
    def __init__(self, bus, store: Store, topics: Topics, verbose: bool = True):
        self.bus, self.store, self.topics, self.verbose = bus, store, topics, verbose
        self.state = "RUNNING"
        bus.subscribe(topics.commands, self.on_command)
        self._publish("startup")

    def _publish(self, why: str):
        self.bus.publish(self.topics.machine_state, {"state": self.state, "why": why}, retain=True)

    def on_command(self, topic: str, msg: dict):
        cmd = msg.get("cmd")
        if cmd not in NEW_STATE:
            return
        if cmd == "SLOW" and self.state == "STOPPED":
            return                                  # a slow-down never weakens a stop
        latency = (time.time() - msg.get("_t", time.time())) * 1000
        self.state = NEW_STATE[cmd]
        self.store.insert("commands", run_id=msg.get("run_id", ""), cmd=cmd, source=msg.get("source", ""),
                          reason=msg.get("reason", ""), latency_ms=round(latency, 2))
        self._publish(f"{cmd} from {msg.get('source')}")
        if self.verbose:
            print(f"[machine] {cmd:<6} from {msg.get('source'):<15} -> {self.state:<8} ({latency:.1f} ms)")


class AgentService:
    def __init__(self, bus, store: Store, topics: Topics, cfg: dict, agent=None,
                 sync: bool = False, verbose: bool = True):
        """sync=True decides inside the bus callback instead of a worker thread, so every
        decision sees the scene exactly as it was when the event fired (evaluation)."""
        self.bus, self.store, self.topics, self.cfg = bus, store, topics, cfg
        self.sync, self.verbose = sync, verbose
        self.agent = agent or make_agent(cfg)
        self.tools = ToolBox(bus, store, topics, cfg["risk"])
        self._q: queue.Queue = queue.Queue()
        bus.subscribe(topics.telemetry, self.on_telemetry)
        bus.subscribe(topics.machine_state, self.on_machine_state)
        bus.subscribe(topics.events, self.on_event)
        bus.subscribe(topics.approval_response, self.on_approval)
        if not sync:
            threading.Thread(target=self._worker, daemon=True).start()
        if verbose:
            print(f"[agent] ready, brain = {self.agent.name}")

    # ---------- bus callbacks: quick, never call the LLM here ----------
    def on_telemetry(self, topic: str, msg: dict):
        rows = [{"run_id": msg["run_id"], "t": msg["t"], **p} for p in msg["pairs"]]
        self.tools.telemetry.extend(rows)
        self.store.insert_many("telemetry", rows)

    def on_machine_state(self, topic: str, msg: dict):
        self.tools.machine_state = msg["state"]

    def on_event(self, topic: str, msg: dict):
        self.store.insert("events", **msg)
        if self.sync:
            self._decide(msg)
        else:
            self._q.put(msg)

    def on_approval(self, topic: str, msg: dict):
        aid, decision = msg.get("approval_id"), msg.get("decision")
        rows = self.store.query("SELECT * FROM approvals WHERE id=?", (aid,))
        if decision not in ("approve", "deny") or not rows or rows[0]["status"] != "pending":
            return
        if decision == "deny":
            self.store.update("approvals", aid, status="denied", resolved_ts=time.time())
            return
        self.tools.run_id = rows[0]["run_id"] or self.tools.run_id
        near = self.tools._nearest_now(live=True)       # re-check safety at the moment of approval
        if near is not None and near <= self.cfg["risk"]["caution_m"]:
            self.store.update("approvals", aid, status="blocked: worker nearby", resolved_ts=time.time())
            if self.verbose:
                print(f"[agent] approval {aid} blocked: a worker is {near} m away")
            return
        self.store.update("approvals", aid, status="approved", resolved_ts=time.time())
        self.bus.publish(self.topics.commands, {"cmd": "RESUME", "source": "supervisor",
                                                "reason": f"supervisor approved request {aid}",
                                                "run_id": rows[0]["run_id"]})

    # ---------- the slow path ----------
    def _worker(self):
        while True:
            event = self._q.get()
            try:
                self._decide(event)
            finally:
                self._q.task_done()

    def _decide(self, event: dict):
        try:
            d = run_agent(self.agent, event, self.tools)
        except Exception as e:
            print(f"[agent] could not decide on event {event.get('id')}: {e!r}")
            return
        self.store.insert("decisions", **{**d, "tools": json.dumps(d["tools"])})
        self.bus.publish(self.topics.decisions, {k: d[k] for k in
                         ("event_id", "level", "action", "reasoning", "source", "latency_ms")})
        if self.verbose:
            print(f"[agent] {d['level']:<8} -> {d['action']:<15} {d['source']:<8} {d['latency_ms']:>6.0f} ms  "
                  f"{d['reasoning']}")

    def drain(self, timeout: float = 60.0):
        t0 = time.time()
        while self._q.unfinished_tasks and time.time() - t0 < timeout:
            time.sleep(0.02)
