"""Draw boxes, distance lines and the status banner on a video frame."""
from __future__ import annotations

import cv2
import numpy as np

from .types import RULE_ACTION, Detection, PairRisk

COLORS = {"SAFE": (80, 175, 76), "CAUTION": (0, 190, 240),
          "DANGER": (0, 120, 255), "CRITICAL": (40, 40, 220)}   # BGR
FONT = cv2.FONT_HERSHEY_SIMPLEX


def draw(frame: np.ndarray, dets: list[Detection], risks: list[PairRisk], level: str,
         fps: float | None = None) -> np.ndarray:
    by_id = {d.track_id: d for d in dets}
    for d in dets:
        x1, y1, x2, y2 = map(int, d.box)
        color = (255, 170, 60) if d.role == "machine" else (235, 235, 235)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1 if d.held else 2)
        if d.role == "machine":
            cv2.line(frame, (x1, y2), (x2, y2), (255, 200, 120), 4)     # ground edge used for distance
        name = f"{d.label} #{d.track_id}" + (" (held)" if d.held else "")
        cv2.putText(frame, name, (x1, max(y1 - 6, 14)), FONT, 0.5, color, 1, cv2.LINE_AA)

    for r in risks:
        p = by_id.get(r.person_id)
        if not p or r.level == "SAFE":
            continue
        fx, fy = map(int, p.foot)
        cx, cy = map(int, r.contact_px)
        cv2.line(frame, (fx, fy), (cx, cy), COLORS[r.level], 2, cv2.LINE_AA)
        text = f"{r.distance_m:.1f} m" + (f"  TTC {r.ttc_s:.1f}s" if r.ttc_s else "")
        cv2.putText(frame, text, (fx + 6, fy + 18), FONT, 0.55, COLORS[r.level], 2, cv2.LINE_AA)

    banner = f"{level}   rules: {RULE_ACTION[level]}" + (f"   {fps:.0f} fps" if fps else "")
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 34), COLORS[level], -1)
    cv2.putText(frame, banner, (10, 24), FONT, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return frame


def scenario_background(name: str, w: int, h: int, edge_y: float) -> np.ndarray:
    """A plain 'site' for scripted scenarios: sky, ground, and a label."""
    bg = np.full((h, w, 3), (52, 44, 38), np.uint8)
    bg[int(edge_y) - 60:] = (58, 66, 72)
    for y in range(int(edge_y) - 60, h, 40):                           # faint 1 m grid
        cv2.line(bg, (0, y), (w, y), (66, 74, 80), 1)
    cv2.putText(bg, f"SIMULATED CAMERA | scenario: {name} | grid = 1 m", (12, h - 12), FONT, 0.55,
                (150, 160, 170), 1, cv2.LINE_AA)
    return bg
