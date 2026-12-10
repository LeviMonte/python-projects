from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class DepthEstimate:
    z_m: float
    z_min_m: float
    z_max_m: float
    source: str

    def within(self, lo: float, hi: float) -> bool:
        return self.z_min_m >= lo and self.z_max_m <= hi


def estimate_depth_from_size(pixel_long_side: float,
                             box_angle_rad: float,
                             fx: float, fy: float,
                             target_size_m: float,
                             size_scale: float = 1.0,
                             rel_error: float = 0.30) -> DepthEstimate:
    if pixel_long_side <= 0:
        raise ValueError("pixel_long_side must be positive")
    ca, sa = math.cos(box_angle_rad), math.sin(box_angle_rad)
    f_eff = math.sqrt((fx * ca) ** 2 + (fy * sa) ** 2)
    z = size_scale * (target_size_m * f_eff) / pixel_long_side
    return DepthEstimate(
        z_m=z,
        z_min_m=z * (1.0 - rel_error),
        z_max_m=z * (1.0 + rel_error),
        source="mono_size",
    )


def fit_size_scale(samples: list[tuple[float, float]],
                   fx: float, target_size_m: float) -> float:
    if not samples:
        raise ValueError("need at least one sample")
    num = den = 0.0
    for true_z, px in samples:
        pred = (target_size_m * fx) / px
        num += pred * true_z
        den += pred * pred
    return num / den
