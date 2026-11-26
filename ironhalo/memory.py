"""Track memory: do not forget an object the moment the detector misses it.

A detector can lose an object for a moment even though it is still there: dust, a worker
behind the bucket, or an excavator seen from behind (a view that is rare in the training
photos). Without memory, a missed machine means "no machine", the risk drops to SAFE and
the alarm clears while the worker is still next to it.

So for a short time after a track disappears, its last known box is kept and marked
`held`. Machines are held longer than people: a 20-tonne excavator does not vanish in a
second, and it moves slowly, so its last box stays a good estimate. If the tracker gives
the same object a new ID when it comes back, the new box replaces the held one.
"""
from __future__ import annotations

from dataclasses import replace

from .types import Detection


def _iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


class TrackMemory:
    def __init__(self, person_s: float = 1.0, machine_s: float = 5.0, same_iou: float = 0.3):
        self.hold = {"person": person_s, "machine": machine_s}
        self.same_iou = same_iou
        self._last: dict[int, tuple[float, Detection]] = {}   # track_id -> (time seen, detection)

    def update(self, dets: list[Detection], t: float) -> list[Detection]:
        for d in dets:
            self._last[d.track_id] = (t, d)
        seen = {d.track_id for d in dets}
        out = list(dets)
        for tid, (ts, d) in list(self._last.items()):
            if tid in seen:
                continue
            if t - ts > self.hold.get(d.role, 0.0):
                del self._last[tid]                  # gone for too long: it really left
                continue
            if any(o.role == d.role and _iou(o.box, d.box) >= self.same_iou for o in dets):
                del self._last[tid]                  # it came back under a new track ID
                continue
            out.append(replace(d, held=True))
        return out
