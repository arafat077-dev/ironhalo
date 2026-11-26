"""Turning pixels into metres on the ground.

A camera sees a flat image, but a collision happens on the ground. Two ways to bridge it:

1. Calibrated (accurate): four points on the ground whose real positions are known
   (e.g. cones 10 m apart) give a homography, a 3x3 matrix that maps any image point
   lying on the ground to real metres. Made with scripts/calibrate.py.

2. Uncalibrated (default): a worker's own height is the ruler. People are about 1.7 m
   tall, so their box height in pixels gives pixels-per-metre where they stand. This
   errs on the safe side: ground depth looks squashed in an image, so distances towards
   or away from the camera come out SHORTER than reality, never longer.

The machine's footprint is the bottom edge of its box (where its tracks touch the
ground); the worker is their foot point. Distance = shortest distance between them on
the ground. A foot inside the machine's box counts as contact (0 m), again erring safe.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from .types import Detection


def load_calibration(path: str | Path | None):
    """3x3 homography (image px -> ground m) from a calibration YAML, or None."""
    if not path:
        return None
    import cv2

    cal = yaml.safe_load(Path(path).read_text())
    img = np.float32(cal["image_points"])
    gnd = np.float32(cal["ground_points_m"])
    if img.shape != (4, 2) or gnd.shape != (4, 2):
        raise ValueError(f"{path}: need exactly 4 image points and 4 ground points")
    return cv2.getPerspectiveTransform(img, gnd)


def point_to_segment(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[float, np.ndarray]:
    """Distance from point p to segment ab, and the nearest point on the segment."""
    ab = b - a
    den = float(ab @ ab)
    u = 0.0 if den == 0 else float(np.clip((p - a) @ ab / den, 0.0, 1.0))
    q = a + u * ab
    return float(np.linalg.norm(p - q)), q


def closest_approach(p: np.ndarray, v: np.ndarray, a: np.ndarray, b: np.ndarray,
                     horizon_s: float, steps: int = 26) -> float:
    """If a worker at p keeps moving with velocity v, the closest they get to segment ab
    within the next horizon_s seconds (metres)."""
    s = np.linspace(0.0, horizon_s, steps)[:, None]
    path = p + s * v
    ab = b - a
    den = float(ab @ ab)
    u = np.zeros(steps) if den == 0 else np.clip((path - a) @ ab / den, 0.0, 1.0)
    nearest = a + u[:, None] * ab
    return float(np.min(np.linalg.norm(path - nearest, axis=1)))


class GroundMapper:
    def __init__(self, geo_cfg: dict, homography=None):
        self.person_h = geo_cfg.get("person_height_m", 1.7)
        self.H = homography if homography is not None else load_calibration(geo_cfg.get("calibration_file"))

    @property
    def calibrated(self) -> bool:
        return self.H is not None

    def to_ground(self, pts_px) -> np.ndarray:
        import cv2

        pts = np.asarray(pts_px, np.float32).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.H).reshape(-1, 2).astype(float)

    def project(self, person: Detection, machine: Detection, px_per_m: float):
        """Ground coordinates (m) of the worker's foot and both ends of the machine's front edge."""
        x1, _, x2, y2 = machine.box
        pts = np.array([person.foot, (x1, y2), (x2, y2)], float)
        g = self.to_ground(pts) if self.calibrated else pts / max(px_per_m, 1e-6)
        return g[0], g[1], g[2]

    @staticmethod
    def overlaps(person: Detection, machine: Detection) -> bool:
        fx, fy = person.foot
        x1, y1, x2, y2 = machine.box
        return x1 <= fx <= x2 and y1 <= fy <= y2

    @staticmethod
    def on_machine(person: Detection, machine: Detection, inside: float = 0.7, raised: float = 0.15) -> bool:
        """The machine's operator, not a worker at risk: most of the person's box lies inside the
        machine's box AND their feet are clearly above the machine's ground line (they sit in the cab).
        A worker standing in front of a machine has their feet at or below its ground line."""
        px1, py1, px2, py2 = person.box
        mx1, my1, mx2, my2 = machine.box
        iw = max(0.0, min(px2, mx2) - max(px1, mx1))
        ih = max(0.0, min(py2, my2) - max(py1, my1))
        share = iw * ih / max((px2 - px1) * (py2 - py1), 1e-6)
        if machine.frame_size and my2 >= machine.frame_size[1] * 0.98:
            # The machine runs off the bottom of the frame, so its ground line is not visible:
            # only a person entirely inside its box counts as on it.
            return share >= 0.9
        return share >= inside and py2 < my2 - raised * (my2 - my1)

    @staticmethod
    def contact_px(person: Detection, machine: Detection) -> tuple[float, float]:
        """Nearest point on the machine's front edge, in pixels (for drawing the line)."""
        x1, _, x2, y2 = machine.box
        _, q = point_to_segment(np.array(person.foot, float), np.array([x1, y2], float),
                                np.array([x2, y2], float))
        return float(q[0]), float(q[1])
