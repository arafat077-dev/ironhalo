"""Data passed between the stages of the pipeline."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional

LEVELS = ["SAFE", "CAUTION", "DANGER", "CRITICAL"]

# What the fast safety rules do at each level. STOP is sent straight to the machine.
RULE_ACTION = {"SAFE": "NONE", "CAUTION": "MONITOR", "DANGER": "WARN", "CRITICAL": "STOP"}


def level_rank(level: str) -> int:
    return LEVELS.index(level)


@dataclass
class Detection:
    """One tracked object in one frame."""
    track_id: int
    label: str                                # model class name, e.g. "excavator"
    role: str                                 # "person" or "machine"
    conf: float
    box: tuple[float, float, float, float]    # x1, y1, x2, y2 in pixels
    frame_size: tuple[int, int] | None = None # (width, height) of the video frame, if known
    held: bool = False                        # not seen this frame; last known position kept (memory.py)

    @property
    def foot(self) -> tuple[float, float]:
        """Bottom-centre of the box: where a person stands on the ground."""
        x1, _, x2, y2 = self.box
        return ((x1 + x2) / 2, y2)

    @property
    def height(self) -> float:
        return self.box[3] - self.box[1]


@dataclass
class PairRisk:
    """Risk between one worker and one machine in one frame."""
    person_id: int
    machine_id: int
    distance_m: float
    closing_mps: float            # positive = getting closer
    ttc_s: Optional[float]        # time-to-collision; None when not approaching
    level: str
    predicted_min_m: float = 0.0  # closest the worker will get if they keep walking this way
    contact_px: tuple[float, float] = (0.0, 0.0)   # nearest point on the machine (for drawing)


@dataclass
class SafetyEvent:
    """Published only when the overall risk level changes, not every frame."""
    t: float                      # video time, seconds
    frame: int
    level: str
    previous: str
    action: str                   # the fast rules' action: NONE / MONITOR / WARN / STOP
    person_id: Optional[int] = None
    machine_id: Optional[int] = None
    distance_m: Optional[float] = None
    ttc_s: Optional[float] = None
    id: str = ""
    run_id: str = ""
    scenario: str = ""

    def to_dict(self) -> dict:
        d = asdict(self)
        for k in ("t", "distance_m", "ttc_s"):
            if d[k] is not None:
                d[k] = round(d[k], 2)
        return d
