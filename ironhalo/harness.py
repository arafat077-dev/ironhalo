"""Run a scripted scenario through the WHOLE system inside one process.

Same code as the live demo (Pipeline -> bus -> MachineSim + AgentService -> tools ->
store); only the bus is the in-memory one and the agent decides synchronously.
Used by evaluate.py and the tests.
"""
from __future__ import annotations

from .bus import MemoryBus, Topics
from .pipeline import Pipeline
from .scenarios import FPS, SCENARIOS
from .services import AgentService, MachineSim
from .store import Store


def run_scenario(name: str, cfg: dict, agent=None) -> dict:
    bus, store, topics = MemoryBus(), Store(":memory:"), Topics(cfg["mqtt"]["prefix"])
    sim = MachineSim(bus, store, topics, verbose=False)
    AgentService(bus, store, topics, cfg, agent=agent, sync=True, verbose=False)
    pipe = Pipeline(cfg, bus, scenario=name)

    events, step_ms, reach_t, min_d = [], [], None, None
    for i, dets in enumerate(SCENARIOS[name]()):
        t = i / FPS
        risks, ev = pipe.step(i, t, dets)
        step_ms.append(pipe.step_ms)
        if risks:
            d = min(r.distance_m for r in risks)
            min_d = d if min_d is None else min(min_d, d)
            if reach_t is None and d <= 0.5:
                reach_t = t                     # when the worker would actually touch the machine
        if ev:
            events.append(ev.to_dict())

    decisions = store.query("SELECT * FROM decisions ORDER BY id")
    stop = next((e for e in events if e["action"] == "STOP"), None)
    warn = next((e for e in events if e["level"] in ("DANGER", "CRITICAL")), None)
    step_ms.sort()
    return {
        "scenario": name,
        "levels": [e["level"] for e in events],
        "agent_actions": [d["action"] for d in decisions],
        "decisions": decisions,
        "commands": [(c["cmd"], c["source"]) for c in store.query("SELECT * FROM commands ORDER BY id")],
        "stopped": stop is not None,
        "first_warning_t": warn["t"] if warn else None,
        "stop_t": stop["t"] if stop else None,
        "stop_distance_m": stop["distance_m"] if stop else None,
        "reach_t": reach_t,
        "warning_lead_s": round(reach_t - warn["t"], 2) if (reach_t is not None and warn) else None,
        "min_distance_m": None if min_d is None else round(min_d, 2),
        "alerts": len(store.query("SELECT id FROM alerts")),
        "incidents": len(store.query("SELECT id FROM incidents")),
        "approvals": [a["status"] for a in store.query("SELECT status FROM approvals")],
        "final_machine_state": sim.state,
        "step_ms_mean": round(sum(step_ms) / len(step_ms), 4),
        "step_ms_p95": round(step_ms[int(len(step_ms) * 0.95)], 4),
    }
