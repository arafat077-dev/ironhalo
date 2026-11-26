"""Perception: YOLO finds people and machines in each frame, ByteTrack gives each one a
stable ID across frames (so "worker 3" stays worker 3 while walking)."""
from __future__ import annotations

from .types import Detection


class Detector:
    def __init__(self, model_path: str, class_roles: dict, conf: float = 0.35, imgsz: int = 640,
                 tracker: str = "bytetrack.yaml"):
        from ultralytics import YOLO   # imported here so scenarios and tests need no PyTorch

        self.model = YOLO(model_path, task="detect")   # task needed for exported (OpenVINO) models
        self.names = self.model.names
        self.roles = {k.lower(): v for k, v in class_roles.items()}
        self.conf, self.imgsz, self.tracker = conf, imgsz, tracker

    def __call__(self, frame) -> list[Detection]:
        r = self.model.track(frame, persist=True, conf=self.conf, imgsz=self.imgsz,
                             tracker=self.tracker, verbose=False)[0]
        if r.boxes is None or r.boxes.id is None:
            return []
        out, size = [], (frame.shape[1], frame.shape[0])
        for box, tid, cls, conf in zip(r.boxes.xyxy.tolist(), r.boxes.id.int().tolist(),
                                       r.boxes.cls.int().tolist(), r.boxes.conf.tolist()):
            role = self.roles.get(self.names[cls].lower())
            if role:
                out.append(Detection(tid, self.names[cls], role, conf, tuple(box), size))
        return out
