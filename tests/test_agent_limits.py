"""Gemini rate limits: clear error text, model fallback, and the SAFE triage (no network)."""
from google.genai import errors

from ironhalo.agent import GeminiAgent, explain_error, quota_name, retry_delay, run_agent
from ironhalo.tools import ToolBox

LIMIT = {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "quota", "details": [
    {"@type": "type.googleapis.com/google.rpc.QuotaFailure",
     "violations": [{"quotaId": "GenerateRequestsPerMinutePerProjectPerModel-FreeTier"}]},
    {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "41s"}]}}


def test_rate_limit_is_explained():
    e = errors.ClientError(429, LIMIT)
    assert retry_delay(e) == 41 and quota_name(e) == "per-minute limit"
    assert explain_error(e) == "ClientError 429 RESOURCE_EXHAUSTED (per-minute limit, retry in 41s)"


class FakeModels:
    def __init__(self, limited):
        self.limited, self.asked = limited, []

    def generate_content(self, model, contents, config):
        self.asked.append(model)
        if model in self.limited:
            raise errors.ClientError(429, LIMIT)
        return type("R", (), {"text": f"decided by {model}"})()


def agent_with(limited):
    a = GeminiAgent.__new__(GeminiAgent)
    from google.genai import types
    a.types, a.models, a.model, a._rest_until = types, ["m1", "m2"], "m1", {}
    a.client = type("C", (), {"models": FakeModels(limited)})()
    return a


EVENT = {"level": "CRITICAL", "previous": "SAFE", "action": "STOP", "t": 1.0, "person_id": 1}


def test_falls_back_to_next_model_and_rests_the_limited_one():
    a, tb = agent_with({"m1"}), ToolBox(None, None, None, {})
    tb.begin(EVENT)
    assert a.decide(EVENT, tb) == "decided by m2"
    assert a.decide(EVENT, tb) == "decided by m2"
    assert a.client.models.asked == ["m1", "m2", "m2"]     # m1 rests, not asked again


def test_safe_and_running_skips_the_ai():
    a, tb = agent_with(set()), ToolBox(None, None, None, {})
    d = run_agent(a, {**EVENT, "level": "SAFE", "previous": "CAUTION", "action": "NONE"}, tb)
    assert d["source"] == "triage" and d["action"] == "NO_ACTION" and a.client.models.asked == []
