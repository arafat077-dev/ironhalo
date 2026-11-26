"""Collision risk for every worker-machine pair, every frame.

For each pair:
  distance (m)          from geometry.GroundMapper
  closing speed (m/s)   slope of the distance over the last ~1 s, by least squares, so
                        one noisy frame cannot fake a high speed. Positive = closer.
  time-to-collision (s) distance / closing speed, only while actually approaching
  predicted closest (m) if the worker keeps walking the same way, how close they will
                        get in the next few seconds. Separates "passing by" from
                        "heading straight at the machine". Used by the agent, not the rules.
and a level from the thresholds in configs/settings.yaml (distance and TTC only).
"""
from __future__ import annotations

from collections import defaultdict, deque

import numpy as np

from .geometry import GroundMapper, closest_approach, point_to_segment
from .types import Detection, PairRisk


def slope(samples: list[tuple[float, float]]) -> float:
    """Least-squares slope of (t, value) samples."""
    n = len(samples)
    mt = sum(t for t, _ in samples) / n
    mv = sum(v for _, v in samples) / n
    num = sum((t - mt) * (v - mv) for t, v in samples)
    den = sum((t - mt) ** 2 for t, _ in samples)
    return num / den if den > 1e-9 else 0.0


def classify(d: float, ttc: float | None, c: dict) -> str:
    if d <= c["critical_m"] or (ttc is not None and ttc <= c["ttc_critical_s"]):
        return "CRITICAL"
    if d <= c["danger_m"] or (ttc is not None and ttc <= c["ttc_danger_s"]):
        return "DANGER"
    if d <= c["caution_m"]:
        return "CAUTION"
    return "SAFE"


def _windowed(hist: deque, t: float, keep: float):
    hist_t = hist
    while hist_t and t - hist_t[0][0] > keep:
        hist_t.popleft()


class RiskEstimator:
    def __init__(self, risk_cfg: dict, mapper: GroundMapper):
        self.c, self.mapper = risk_cfg, mapper
        self.predict_s = risk_cfg.get("predict_s", 5.0)
        self.dist_hist: dict[tuple[int, int], deque] = defaultdict(deque)
        self.pos_hist: dict[int, deque] = defaultdict(deque)   # worker ground positions
        self.scale: dict[int, float] = {}                       # smoothed pixels-per-metre

    def _px_per_m(self, p: Detection) -> float:
        raw = max(p.height, 1.0) / self.mapper.person_h
        prev = self.scale.get(p.track_id)
        self.scale[p.track_id] = raw if prev is None else 0.7 * prev + 0.3 * raw
        return self.scale[p.track_id]

    def _velocity(self, pid: int) -> np.ndarray:
        h = self.pos_hist[pid]
        if len(h) < 3 or h[-1][0] - h[0][0] < 0.2:
            return np.zeros(2)
        return np.array([slope([(t, x) for t, x, _ in h]), slope([(t, y) for t, _, y in h])])

    def update(self, detections: list[Detection], t: float) -> list[PairRisk]:
        persons = [d for d in detections if d.role == "person"]
        machines = [d for d in detections if d.role == "machine"]
        risks, seen = [], set()

        # The machine's own operator sits inside it: not a worker at risk.
        persons = [p for p in persons if not any(self.mapper.on_machine(p, m) for m in machines)]
        for p in persons:
            ppm = self._px_per_m(p)
            vel_ready = False
            for m in machines:
                key = (p.track_id, m.track_id)
                seen.add(key)
                foot, a, b = self.mapper.project(p, m, ppm)
                if not vel_ready:                     # one position sample per worker per frame
                    ph = self.pos_hist[p.track_id]
                    ph.append((t, float(foot[0]), float(foot[1])))
                    _windowed(ph, t, self.c["history_s"])
                    vel, vel_ready = self._velocity(p.track_id), True

                overlap = self.mapper.overlaps(p, m)
                dist = 0.0 if overlap else point_to_segment(foot, a, b)[0]
                predicted = 0.0 if overlap else min(dist, closest_approach(foot, vel, a, b, self.predict_s))

                hist = self.dist_hist[key]
                hist.append((t, dist))
                _windowed(hist, t, self.c["history_s"])
                closing = 0.0
                if len(hist) >= 3 and hist[-1][0] - hist[0][0] >= 0.2:
                    closing = -slope(list(hist))
                ttc = dist / closing if closing >= self.c["min_closing_mps"] else None

                risks.append(PairRisk(p.track_id, m.track_id, dist, closing, ttc,
                                      classify(dist, ttc, self.c), predicted,
                                      self.mapper.contact_px(p, m)))

        for key in list(self.dist_hist):              # forget what is no longer visible
            if key not in seen:
                del self.dist_hist[key]
        alive = {p.track_id for p in persons}
        for pid in list(self.scale):
            if pid not in alive:
                self.scale.pop(pid, None)
                self.pos_hist.pop(pid, None)
        return risks
