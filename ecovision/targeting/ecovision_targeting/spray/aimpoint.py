# MIT License -- see LICENSE file.
"""Aim-point lookup: where in the image does the spray actually land?

The impact-point calibration step records, for each standoff distance, the
pixel the dyed-water spray actually hit and its dispersion radius. At runtime
we linearly interpolate between calibrated distances to get the aim point for
the current depth estimate. Outside the calibrated range -> None (never
extrapolate an impact point; refusing to fire is the safe behavior).
"""

from __future__ import annotations


def aim_point_for_distance(impact_points: list[dict], z_m: float,
                           ) -> tuple[float, float, float] | None:
    """Interpolated (u, v, dispersion_radius_px) at distance ``z_m``.

    ``impact_points`` must be sorted by distance_m (Calibration guarantees
    this). Returns None if z is outside the calibrated distance range.
    """
    if not impact_points:
        return None
    lo = impact_points[0]["distance_m"]
    hi = impact_points[-1]["distance_m"]
    if not (lo <= z_m <= hi):
        return None

    for a, b in zip(impact_points, impact_points[1:]):
        if a["distance_m"] <= z_m <= b["distance_m"]:
            span = b["distance_m"] - a["distance_m"]
            t = 0.0 if span == 0 else (z_m - a["distance_m"]) / span
            u = a["u"] + t * (b["u"] - a["u"])
            v = a["v"] + t * (b["v"] - a["v"])
            r = (a["dispersion_radius_px"]
                 + t * (b["dispersion_radius_px"] - a["dispersion_radius_px"]))
            return u, v, r
    # single calibrated point and z == that distance
    p = impact_points[0]
    return p["u"], p["v"], p["dispersion_radius_px"]
