"""Scripted test scenarios: fake detections whose true geometry we know exactly.

They let us test the risk logic, the rules, the agent and the guardrails without a GPU
or a video, repeatably. They are also the scenarios for the agent decision log the
course asks for, including ones where the agent must NOT act.

Scene: 1280x720 image, 40 px = 1 m. A worker's box is 68 px tall (1.7 m), so the
person-height ruler gives exactly 40 px/m. The excavator's front edge (where its tracks
meet the ground) is the line y = 360 from x = 760 to x = 1000.
"""
from __future__ import annotations

from .types import Detection

W, H, FPS = 1280, 720, 30
PX_PER_M = 40.0
EDGE_Y = 360.0
MX1, MX2 = 760.0, 1000.0
MACHINE = Detection(1, "excavator", "machine", 0.95, (MX1, 170.0, MX2, EDGE_Y))


def person(track_id: int, x: float, y: float) -> Detection:
    """A 1.7 m worker whose feet are at pixel (x, y)."""
    return Detection(track_id, "person", "person", 0.9, (x - 16, y - 68, x + 16, y))


def m(metres: float) -> float:
    return metres * PX_PER_M


def approach(n: int = 210):
    """Worker jogs straight at the excavator at 2.5 m/s from 14 m away.
    Expect: warning from time-to-collision before the 5 m rule, then STOP."""
    for i in range(n):
        x = MX1 - m(14) + m(2.5) * i / FPS
        yield [MACHINE, person(2, min(x, MX1 - m(0.1)), EDGE_Y)]


def walk_past(n: int = 240):
    """Worker walks past 12 m to the side. Expect: nothing at all; the agent is never called."""
    for i in range(n):
        yield [MACHINE, person(2, MX1 - m(12), 100 + m(1.4) * i / FPS)]


def caution_pass(n: int = 390):
    """Worker walks along the front of the machine 8 m away, inside the 10 m caution zone,
    and on past it. Their path never comes closer than 8 m.
    Expect: CAUTION then SAFE; the agent sees the path and stays silent."""
    for i in range(n):
        yield [MACHINE, person(2, MX1 - m(8) + m(1.8) * i / FPS, EDGE_Y + m(8))]


def stand_near(n: int = 330):
    """Worker is already standing 4 m from the machine (a maintenance job), then walks off.
    Expect: DANGER by distance, but they are not moving towards it: operator alert only,
    no slowdown."""
    for i in range(n):
        t = i / FPS
        yield [MACHINE, person(2, MX1 - m(4) - m(1.5) * max(t - 5.0, 0.0), EDGE_Y)]


def retreat(n: int = 210):
    """Worker starts 1.5 m from the machine and walks away at 2 m/s.
    Expect: STOP, then the level steps down to SAFE; resuming needs a human's approval."""
    for i in range(n):
        yield [MACHINE, person(2, MX1 - m(1.5) - m(2.0) * i / FPS, EDGE_Y)]


def two_workers(n: int = 270):
    """Worker 2 walks past at 8 m (harmless); worker 3 runs at the machine's corner.
    Expect: the agent ignores worker 2 and acts on worker 3."""
    for i in range(n):
        t = i / FPS
        yield [MACHINE,
               person(2, MX1 - m(8) + m(1.8) * t, EDGE_Y + m(8)),
               person(3, min(MX1 - m(14) + m(2.0) * t, MX1 - m(0.3)), EDGE_Y + m(1))]


SCENARIOS = {"approach": approach, "walk_past": walk_past, "caution_pass": caution_pass,
             "stand_near": stand_near, "retreat": retreat, "two_workers": two_workers}

# Ground truth for evaluate.py and the tests: the levels the rules must pass through,
# whether the machine must be stopped, and the agent's decision for each event.
EXPECTED = {
    "approach":     {"levels": ["CAUTION", "DANGER", "CRITICAL"], "stop": True,
                     "agent": ["ALERT", "SLOW_DOWN", "REPORT_INCIDENT"]},
    "walk_past":    {"levels": [], "stop": False, "agent": []},
    "caution_pass": {"levels": ["CAUTION", "SAFE"], "stop": False, "agent": ["NO_ACTION", "NO_ACTION"]},
    "stand_near":   {"levels": ["DANGER", "CAUTION", "SAFE"], "stop": False,
                     "agent": ["ALERT", "NO_ACTION", "NO_ACTION"]},
    "retreat":      {"levels": ["CRITICAL", "DANGER", "CAUTION", "SAFE"], "stop": True,
                     "agent": ["REPORT_INCIDENT", "ALERT", "NO_ACTION", "REQUEST_RESUME"]},
    "two_workers":  {"levels": ["CAUTION", "DANGER", "CRITICAL"], "stop": True,
                     "agent": ["NO_ACTION", "SLOW_DOWN", "REPORT_INCIDENT"]},
}
