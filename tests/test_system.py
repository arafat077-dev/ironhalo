"""Whole system: scenarios end to end, guardrails, approvals, the Gemini adapter, the bus."""
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from ironhalo.agent import GeminiAgent, OfflinePolicy, derive_action, run_agent
from ironhalo.bus import MemoryBus, Topics
from ironhalo.harness import run_scenario
from ironhalo.scenarios import EXPECTED, SCENARIOS
from ironhalo.services import AgentService, MachineSim
from ironhalo.store import Store
from ironhalo.tools import ToolBox

CFG = yaml.safe_load((Path(__file__).parent.parent / "configs/settings.yaml").read_text())


# ------------------------------------------------------------ scenarios through the whole system
@pytest.mark.parametrize("name", list(SCENARIOS))
def test_scenario(name):
    r, exp = run_scenario(name, CFG, OfflinePolicy()), EXPECTED[name]
    assert r["levels"] == exp["levels"]
    assert r["stopped"] == exp["stop"]
    assert r["agent_actions"] == exp["agent"]


def test_only_the_rules_ever_stop_the_machine():
    for name in SCENARIOS:
        for cmd, source in run_scenario(name, CFG, OfflinePolicy())["commands"]:
            if cmd == "STOP":
                assert source == "rules"


def test_stop_happens_before_contact_with_warning_lead():
    r = run_scenario("approach", CFG, OfflinePolicy())
    assert r["stop_t"] < r["reach_t"] and r["warning_lead_s"] > 2.0


def test_warning_comes_from_ttc_before_the_distance_rule():
    r = run_scenario("approach", CFG, OfflinePolicy())
    danger = next(d for d in r["decisions"] if d["level"] == "DANGER")
    assert "7.5 m" in danger["reasoning"]            # warned at 7.5 m, not at the 5 m rule


def test_agent_ignores_the_passer_by_and_acts_on_the_runner():
    r = run_scenario("two_workers", CFG, OfflinePolicy())
    caution, danger = r["decisions"][0], r["decisions"][1]
    assert caution["action"] == "NO_ACTION" and "Worker 2" in caution["reasoning"]
    assert danger["action"] == "SLOW_DOWN" and "Worker 3" in danger["reasoning"]


def test_retreat_waits_for_a_human_before_resuming():
    r = run_scenario("retreat", CFG, OfflinePolicy())
    assert r["approvals"] == ["pending"] and r["final_machine_state"] == "STOPPED"


# ------------------------------------------------------------ guardrails
def toolbox(state="RUNNING", samples=()):
    bus, store, topics = MemoryBus(), Store(":memory:"), Topics()
    sent = []
    bus.subscribe(topics.commands, lambda t, p: sent.append(p))
    tb = ToolBox(bus, store, topics, CFG["risk"])
    tb.machine_state = state
    tb.telemetry.extend({"run_id": "r1", "t": t, "person_id": 1, "machine_id": 9, "distance_m": d,
                         "closing_mps": 0.0, "ttc_s": None, "predicted_min_m": d, "level": "SAFE"}
                        for t, d in samples)
    tb.begin({"id": "r1-1", "run_id": "r1", "t": samples[-1][0] if samples else 0.0})
    return tb, store, sent


def test_resume_refused_while_worker_in_caution_zone():
    tb, _, sent = toolbox("STOPPED", [(0.0, 8.0), (0.1, 8.0), (0.2, 8.0)])
    assert tb.request_resume("clear")["status"] == "refused" and sent == []


def test_stopped_machine_needs_human_approval_to_resume():
    tb, store, sent = toolbox("STOPPED", [(0.0, 20.0), (0.1, 20.0)])
    assert tb.request_resume("clear")["status"] == "waiting_for_human_approval"
    assert sent == [] and store.query("SELECT status FROM approvals")[0]["status"] == "pending"


def test_slowed_machine_resumes_without_approval():
    tb, _, sent = toolbox("SLOWED", [(0.0, 20.0), (0.1, 20.0)])
    assert tb.request_resume("clear")["status"] == "resumed" and sent[0]["cmd"] == "RESUME"


def test_agent_cannot_slow_a_stopped_machine():
    tb, _, sent = toolbox("STOPPED")
    assert tb.request_slowdown("x")["status"] == "refused" and sent == []


def test_slow_command_never_weakens_a_stop():
    bus, store, topics = MemoryBus(), Store(":memory:"), Topics()
    sim = MachineSim(bus, store, topics, verbose=False)
    bus.publish(topics.commands, {"cmd": "STOP", "source": "rules"})
    bus.publish(topics.commands, {"cmd": "SLOW", "source": "agent"})
    assert sim.state == "STOPPED"


def test_duplicate_alerts_are_suppressed():
    tb, store, _ = toolbox()
    assert tb.send_alert("operator", "warning", "x")["status"] == "sent"
    assert tb.send_alert("operator", "warning", "x")["status"] == "suppressed"
    assert len(store.query("SELECT id FROM alerts")) == 1


def test_bad_arguments_are_refused():
    tb, _, _ = toolbox()
    assert tb.send_alert("everyone", "loud", "x")["status"] == "refused"
    assert tb.create_incident_report("x", "huge")["status"] == "refused"


def test_tools_only_see_the_current_run():
    tb, _, _ = toolbox(samples=[(0.0, 3.0), (0.1, 3.0)])
    tb.telemetry.append({"run_id": "OTHER", "t": 0.1, "person_id": 1, "machine_id": 9, "distance_m": 0.1,
                         "closing_mps": 0, "ttc_s": None, "predicted_min_m": 0.1, "level": "CRITICAL"})
    assert tb.get_zone_state()["workers"][0]["distance_m"] == 3.0


def test_approval_is_blocked_if_a_worker_came_back():
    bus, store, topics = MemoryBus(), Store(":memory:"), Topics()
    sim = MachineSim(bus, store, topics, verbose=False)
    svc = AgentService(bus, store, topics, CFG, agent=OfflinePolicy(), sync=True, verbose=False)
    bus.publish(topics.commands, {"cmd": "STOP", "source": "rules", "run_id": "r1"})
    aid = store.insert("approvals", run_id="r1", event_id="e", request="RESUME", reason="x", status="pending")
    svc.tools.telemetry.append({"run_id": "r1", "t": 9.0, "person_id": 1, "machine_id": 9, "distance_m": 3.0,
                                "closing_mps": 0, "ttc_s": None, "predicted_min_m": 3.0, "level": "DANGER"})
    bus.publish(topics.approval_response, {"approval_id": aid, "decision": "approve"})
    assert sim.state == "STOPPED"
    assert store.query("SELECT status FROM approvals")[0]["status"].startswith("blocked")


def test_approval_resumes_machine_when_clear():
    bus, store, topics = MemoryBus(), Store(":memory:"), Topics()
    sim = MachineSim(bus, store, topics, verbose=False)
    AgentService(bus, store, topics, CFG, agent=OfflinePolicy(), sync=True, verbose=False)
    bus.publish(topics.commands, {"cmd": "STOP", "source": "rules", "run_id": "r1"})
    aid = store.insert("approvals", run_id="r1", event_id="e", request="RESUME", reason="x", status="pending")
    bus.publish(topics.approval_response, {"approval_id": aid, "decision": "approve"})
    assert sim.state == "RUNNING"


# ------------------------------------------------------------ the Gemini adapter, with a fake client
def fake_gemini(behaviour):
    """A GeminiAgent whose client calls the tools the way Gemini's automatic function calling would."""
    from google.genai import types
    g = GeminiAgent.__new__(GeminiAgent)
    g.types, g.model, g.models, g._rest_until = types, "fake", ["fake"], {}

    def generate_content(model, contents, config):
        assert "Safety event" in contents and "safety agent" in config.system_instruction
        return SimpleNamespace(text=behaviour({f.__name__: f for f in config.tools}))
    g.client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    return g


EVENT = {"id": "r1-2", "run_id": "r1", "t": 0.2, "frame": 6, "level": "DANGER", "previous": "CAUTION",
         "action": "WARN", "person_id": 1, "machine_id": 9, "distance_m": 4.0, "ttc_s": 2.0}


def test_gemini_tool_calls_are_logged_and_guardrailed():
    tb, _, sent = toolbox("STOPPED", [(0.0, 6.0), (0.1, 5.0), (0.2, 4.0)])

    def behaviour(f):
        f["get_track_history"](person_id=1)
        f["send_alert"](target="operator", severity="warning", message="Worker close")
        f["request_slowdown"](reason="approaching")            # refused: machine already stopped
        return "Worker 1 is 4 m away; alerted the operator."
    d = run_agent(fake_gemini(behaviour), EVENT, tb)
    assert d["source"] == "gemini" and d["action"] == "ALERT"
    assert [c["tool"] for c in d["tools"]] == ["get_track_history", "send_alert", "request_slowdown"]
    assert d["tools"][2]["result"]["status"] == "refused" and sent == []


def test_gemini_failure_falls_back_to_offline_policy():
    tb, _, _ = toolbox(samples=[(0.0, 6.0), (0.1, 5.0), (0.2, 4.0)])

    def behaviour(f):
        raise TimeoutError("network down")
    d = run_agent(fake_gemini(behaviour), EVENT, tb)
    assert d["source"] == "offline-fallback" and "Gemini call failed" in d["reasoning"]


def test_tools_produce_valid_gemini_function_declarations():
    from google import genai
    from google.genai import types
    tb, _, _ = toolbox()
    client = genai.Client(api_key="not-used")
    names = [types.FunctionDeclaration.from_callable(client=client._api_client, callable=f).name for f in tb.exposed()]
    assert names == ["get_track_history", "get_zone_state", "send_alert", "request_slowdown",
                     "create_incident_report", "request_resume"]


def test_refused_calls_do_not_count_as_actions():
    assert derive_action([{"tool": "request_slowdown", "args": {}, "result": {"status": "refused"}}]) == "NO_ACTION"


# ------------------------------------------------------------ bus
def test_memory_bus_retains_and_stamps_time():
    bus = MemoryBus()
    bus.publish("a/b", {"x": 1}, retain=True)
    got = []
    bus.subscribe("a/b", lambda t, p: got.append(p))
    assert got[0]["x"] == 1 and "_t" in got[0]
