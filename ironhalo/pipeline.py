"""The fast path: detections in, risk + rules + messages out, every frame.

Per frame it estimates risk, runs the fixed rules, and publishes:
  telemetry  every Nth frame: distance, closing speed, TTC, predicted closest per pair
  commands   an immediate STOP the moment the rules reach CRITICAL. No AI in this path:
             the machine stops even if the agent is slow, offline or wrong.
  events     each risk-level change, for the agent and the store
"""
from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path

from .bus import Topics
from .geometry import GroundMapper
from .memory import TrackMemory
from .risk import RiskEstimator
from .rules import SafetyRules
from .types import Detection, PairRisk, SafetyEvent


def _r(v, n=2):
    return None if v is None else round(v, n)


class Pipeline:
    def __init__(self, cfg: dict, bus=None, scenario: str = "", live_dir: str | Path | None = None,
                 homography=None):
        self.cfg, self.bus, self.scenario = cfg, bus, scenario
        self.topics = Topics(cfg["mqtt"]["prefix"])
        self.run_id = time.strftime("%H%M%S-") + uuid.uuid4().hex[:4]
        self.mapper = GroundMapper(cfg["geometry"], homography)
        self.estimator = RiskEstimator(cfg["risk"], self.mapper)
        self.rules = SafetyRules(cfg["rules"]["clear_frames"])
        mem = cfg.get("memory", {})
        self.memory = TrackMemory(mem.get("person_s", 1.0), mem.get("machine_s", 5.0))
        self.last_dets: list[Detection] = []
        self.every = cfg.get("telemetry_every", 3)
        self.live_dir = Path(live_dir) if live_dir else None
        self.n_events, self.step_ms = 0, 0.0
        if self.live_dir:
            self.live_dir.mkdir(parents=True, exist_ok=True)
        if bus:   # simulation only: every run starts with a fresh, running machine
            bus.publish(self.topics.commands, {"cmd": "RESET", "source": "pipeline",
                                               "run_id": self.run_id, "reason": "new run"})

    @property
    def level(self) -> str:
        return self.rules.level

    def step(self, frame_idx: int, t: float, dets: list[Detection]
             ) -> tuple[list[PairRisk], SafetyEvent | None]:
        t0 = time.perf_counter()
        dets = self.last_dets = self.memory.update(dets, t)
        risks = self.estimator.update(dets, t)
        ev = self.rules.step(risks, t, frame_idx)
        if ev:
            self.n_events += 1
            ev.id, ev.run_id, ev.scenario = f"{self.run_id}-{self.n_events}", self.run_id, self.scenario
        self.step_ms = (time.perf_counter() - t0) * 1000

        if self.bus:
            if frame_idx % self.every == 0 and risks:
                self.bus.publish(self.topics.telemetry, {
                    "run_id": self.run_id, "t": round(t, 3),
                    "pairs": [{"person_id": r.person_id, "machine_id": r.machine_id,
                               "distance_m": _r(r.distance_m), "closing_mps": _r(r.closing_mps),
                               "ttc_s": _r(r.ttc_s), "predicted_min_m": _r(r.predicted_min_m),
                               "level": r.level} for r in risks]})
            if ev:
                if ev.action == "STOP":      # the reflex goes straight to the machine
                    self.bus.publish(self.topics.commands, {
                        "cmd": "STOP", "source": "rules", "run_id": self.run_id,
                        "reason": f"worker {ev.person_id} at {ev.distance_m:.1f} m, TTC {_r(ev.ttc_s, 1)} s"})
                self.bus.publish(self.topics.events, ev.to_dict())
        return risks, ev

    def write_live(self, frame, risks: list[PairRisk], t: float, frame_idx: int, fps: float):
        """Latest annotated frame + state for the dashboard, replaced atomically."""
        if not self.live_dir:
            return
        import cv2

        small = cv2.resize(frame, (960, int(frame.shape[0] * 960 / frame.shape[1])))
        tmp = self.live_dir / "frame.tmp.jpg"
        cv2.imwrite(str(tmp), small, [cv2.IMWRITE_JPEG_QUALITY, 80])
        state = {"run_id": self.run_id, "scenario": self.scenario, "t": round(t, 2),
                 "frame": frame_idx, "level": self.level, "fps": round(fps, 1),
                 "calibrated": self.mapper.calibrated, "updated": time.time(),
                 "pairs": [{"person_id": r.person_id, "machine_id": r.machine_id,
                            "distance_m": _r(r.distance_m), "ttc_s": _r(r.ttc_s),
                            "predicted_min_m": _r(r.predicted_min_m), "level": r.level}
                           for r in risks]}
        (self.live_dir / "state.tmp.json").write_text(json.dumps(state))
        for src, dst in (("frame.tmp.jpg", "frame.jpg"), ("state.tmp.json", "state.json")):
            try:
                os.replace(self.live_dir / src, self.live_dir / dst)
            except PermissionError:      # Windows: the dashboard is reading it; skip this frame
                pass
