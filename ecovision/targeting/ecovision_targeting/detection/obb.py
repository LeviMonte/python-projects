from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class OBBDetection:

    cx: float
    cy: float
    w: float
    h: float
    angle: float
    confidence: float
    class_id: int
    timestamp: float = 0.0

    @property
    def long_side_px(self) -> float:
        return max(self.w, self.h)

    @property
    def long_axis_angle(self) -> float:
        return self.angle if self.w >= self.h else self.angle + math.pi / 2


def from_ultralytics_obb(result, timestamp: float = 0.0) -> list[OBBDetection]:
    if result is None or getattr(result, "obb", None) is None:
        return []
    obb = result.obb
    out = []
    xywhr = obb.xywhr.cpu().numpy() if hasattr(obb.xywhr, "cpu") else obb.xywhr
    conf = obb.conf.cpu().numpy() if hasattr(obb.conf, "cpu") else obb.conf
    cls = obb.cls.cpu().numpy() if hasattr(obb.cls, "cpu") else obb.cls
    for i in range(len(xywhr)):
        cx, cy, w, h, r = (float(x) for x in xywhr[i][:5])
        out.append(OBBDetection(cx=cx, cy=cy, w=w, h=h, angle=r,
                                confidence=float(conf[i]),
                                class_id=int(cls[i]),
                                timestamp=timestamp))
    return out


def best_target(detections: list[OBBDetection],
                target_class_id: int,
                min_confidence: float) -> OBBDetection | None:
    candidates = [d for d in detections
                  if d.class_id == target_class_id
                  and d.confidence >= min_confidence]
    return max(candidates, key=lambda d: d.confidence) if candidates else None
