# MIT License -- see LICENSE file.
"""Adapter: consume YOLOv8 OBB (oriented bounding box) detections.

The project's model is an OBB variant -- detections are ROTATED boxes
(cx, cy, w, h, angle), NOT axis-aligned (x, y, w, h). Everything downstream
consumes this dataclass; nothing else in the package touches raw YOLO output.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class OBBDetection:
    """One rotated-box detection, pixels + radians."""

    cx: float          # box center x (pixels)
    cy: float          # box center y (pixels)
    w: float           # box width  (pixels)
    h: float           # box height (pixels)
    angle: float       # rotation (radians, ultralytics xywhr convention)
    confidence: float  # 0..1
    class_id: int
    timestamp: float = 0.0  # capture time (time.monotonic())

    @property
    def long_side_px(self) -> float:
        return max(self.w, self.h)

    @property
    def long_axis_angle(self) -> float:
        """Angle of the LONG axis (the egg mass's length) in image coords."""
        return self.angle if self.w >= self.h else self.angle + math.pi / 2


def from_ultralytics_obb(result, timestamp: float = 0.0) -> list[OBBDetection]:
    """Convert an ultralytics Results object (obb task) to OBBDetection list.

    Uses ``result.obb.xywhr`` (N,5), ``.conf``, ``.cls``. Import-free: only
    duck-types the ultralytics API so this module has no ML dependency.
    """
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
    """Highest-confidence detection of the target class above threshold."""
    candidates = [d for d in detections
                  if d.class_id == target_class_id
                  and d.confidence >= min_confidence]
    return max(candidates, key=lambda d: d.confidence) if candidates else None
