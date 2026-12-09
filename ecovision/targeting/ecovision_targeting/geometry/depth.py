# MIT License -- see LICENSE file.
"""Depth estimation: rangefinder if available, monocular size fallback.

Monocular model:  Z = size_scale * (target_size_m * f_px) / pixel_size

where ``f_px`` is the focal length along the box's long axis (blended from
fx/fy by the box angle) and ``size_scale`` is a correction factor fit during
the depth-calibration step (1.0 if uncalibrated geometry were perfect).

This is a ROUGH estimate -- egg masses vary in size. Every estimate carries
an explicit error band derived from the configured relative size uncertainty,
and the runtime refuses to fire when the band falls outside the calibrated
impact-map range.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class DepthEstimate:
    z_m: float                # best estimate, camera->target along optical axis
    z_min_m: float            # lower bound of error band
    z_max_m: float            # upper bound
    source: str               # "rangefinder" | "mono_size"

    def within(self, lo: float, hi: float) -> bool:
        """True if the whole error band sits inside [lo, hi]."""
        return self.z_min_m >= lo and self.z_max_m <= hi


def estimate_depth_from_size(pixel_long_side: float,
                             box_angle_rad: float,
                             fx: float, fy: float,
                             target_size_m: float,
                             size_scale: float = 1.0,
                             rel_error: float = 0.30) -> DepthEstimate:
    """Monocular depth from apparent size of the OBB long side.

    ``box_angle_rad`` is the OBB rotation; the long side projects onto the
    image axes, so the effective focal length is the angle-weighted blend
    f = sqrt((fx*cos a)^2 + (fy*sin a)^2). For square pixels (fx==fy) this
    reduces to fx exactly, for any angle.
    """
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
    """Fit ``size_scale`` from depth-calibration samples.

    ``samples`` = [(true_distance_m, measured_pixel_long_side), ...].
    Least-squares on scale: true_Z = s * (size*fx/px)  ->  s = mean ratio
    weighted by predicted Z (standard 1-parameter LS through origin).
    """
    if not samples:
        raise ValueError("need at least one sample")
    num = den = 0.0
    for true_z, px in samples:
        pred = (target_size_m * fx) / px
        num += pred * true_z
        den += pred * pred
    return num / den
