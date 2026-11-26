"""The fast safety layer: fixed rules, every frame, no AI.

This is the reflex. An LLM takes seconds to answer; a worker walking at 2 m/s covers
4 m in that time. So the emergency stop is decided here, in microseconds, and the LLM
agent reasons about the event afterwards. The agent can never cancel this stop.

Hysteresis: the level goes UP immediately, but only comes DOWN after `clear_frames`
calm frames in a row. Without it, a worker standing right at 5.0 m would flip the
alarm on and off many times a second.
"""
from __future__ import annotations

from .types import RULE_ACTION, PairRisk, SafetyEvent, level_rank


class SafetyRules:
    def __init__(self, clear_frames: int = 15):
        self.clear_frames = clear_frames
        self.level = "SAFE"
        self._calm = 0

    def step(self, risks: list[PairRisk], t: float, frame: int) -> SafetyEvent | None:
        worst = max(risks, key=lambda r: (level_rank(r.level), -r.distance_m), default=None)
        new = worst.level if worst else "SAFE"

        if level_rank(new) > level_rank(self.level):
            change = True
        elif level_rank(new) < level_rank(self.level):
            self._calm += 1
            change = self._calm >= self.clear_frames
        else:
            self._calm = 0
            change = False
        if not change:
            return None

        prev, self.level, self._calm = self.level, new, 0
        ev = SafetyEvent(t=t, frame=frame, level=new, previous=prev, action=RULE_ACTION[new])
        if worst:
            ev.person_id, ev.machine_id = worst.person_id, worst.machine_id
            ev.distance_m, ev.ttc_s = worst.distance_m, worst.ttc_s
        return ev
