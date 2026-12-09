# MIT License -- see LICENSE file.
"""Calibration + app config: schema, validation, atomic save/load.

Two files:

* ``config.yaml``      -- operator settings (MAVLink connection string, GPIO
                          pin, tolerances, standoff, target size...). Safe
                          defaults are built in; the file overrides them.
* ``calibration.yaml`` -- produced ONLY by the calibration wizard. The
                          targeting runtime refuses to start without a valid,
                          complete, non-stale calibration.

Everything the runtime needs at aim time comes from these two objects; no
magic numbers live in the code.
"""

from __future__ import annotations

import dataclasses
import datetime as _dt
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

CALIBRATION_SCHEMA_VERSION = 1

# Calibration older than this is considered stale (camera remounts, frame
# repairs etc. silently invalidate geometry). Override in config.yaml.
DEFAULT_MAX_CALIBRATION_AGE_DAYS = 90


class CalibrationError(Exception):
    """Raised when calibration is missing, incomplete, stale, or invalid."""


# --------------------------------------------------------------------------
# App config (operator settings, safe defaults built in)
# --------------------------------------------------------------------------

@dataclass
class AppConfig:
    """Operator-tunable settings. All units SI unless noted."""

    # --- MAVLink ---
    # Pi-onboard UART to Pixhawk; the SiK radio carries the GCS link in
    # parallel. Examples: "/dev/serial0" (baud applies), "udp:127.0.0.1:14550",
    # "tcp:127.0.0.1:5760" (SITL).
    mavlink_connection: str = "/dev/serial0"
    mavlink_baud: int = 57600
    heartbeat_timeout_s: float = 2.0

    # --- Camera ---
    image_width: int = 1920
    image_height: int = 1080

    # --- Detection ---
    target_class_id: int = 1            # egg-mass class in the 2-class model
    confidence_threshold: float = 0.80  # project trigger threshold
    stable_frames_required: int = 5     # N consecutive in-tolerance frames

    # --- Target / depth ---
    target_size_m: float = 0.025        # SLF egg mass long axis, ~2.5 cm
    target_size_rel_error: float = 0.30 # +/-30% size uncertainty -> Z band

    # --- Aim / standoff ---
    standoff_m: float = 0.30            # spray distance (calibrated at 30 cm)
    standoff_tolerance_m: float = 0.05
    aim_tolerance_px: float = 25.0      # pixel radius around aim point

    # --- Control clamps (hard safety limits) ---
    max_velocity_ms: float = 0.25       # per-axis velocity clamp
    max_step_m: float = 0.20            # max implied move per command
    max_total_displacement_m: float = 2.0  # from ACQUIRE point; abort beyond
    control_rate_hz: float = 5.0
    kp_lateral: float = 0.8             # m/s per meter of lateral error
    kp_vertical: float = 0.8
    kp_forward: float = 0.5

    # --- Spray ---
    pump_gpio_pin: int = 17
    spray_duration_s: float = 1.0
    spray_cooldown_s: float = 5.0
    max_sprays_per_session: int = 20

    # --- Failsafes ---
    target_lost_timeout_s: float = 1.5  # no detection -> back to SEARCH
    max_calibration_age_days: int = DEFAULT_MAX_CALIBRATION_AGE_DAYS

    # --- Paths ---
    calibration_file: str = "calibration.yaml"
    log_dir: str = "logs"

    @classmethod
    def from_file(cls, path: str | Path | None) -> "AppConfig":
        cfg = cls()
        if path is None:
            return cfg
        p = Path(path)
        if not p.exists():
            return cfg
        data = yaml.safe_load(p.read_text()) or {}
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"Unknown config keys in {p}: {sorted(unknown)}")
        return dataclasses.replace(cfg, **data)


# --------------------------------------------------------------------------
# Calibration schema
# --------------------------------------------------------------------------
# Shape of a valid calibration.yaml. "required" steps gate the targeting
# runtime; "optional" steps improve it but don't block bench mode.

_REQUIRED_STEPS = ("intrinsics", "nozzle_offset", "impact_map", "depth")
_OPTIONAL_STEPS = ("latency", "validation")


def _is_num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _require(cond: bool, msg: str, errors: list[str]) -> None:
    if not cond:
        errors.append(msg)


def validate_calibration_dict(data: dict) -> list[str]:
    """Validate a calibration dict against the schema.

    Returns a list of human-readable problems; empty list == valid.
    """
    errors: list[str] = []
    if not isinstance(data, dict):
        return ["calibration file is not a mapping"]

    _require(data.get("schema_version") == CALIBRATION_SCHEMA_VERSION,
             f"schema_version must be {CALIBRATION_SCHEMA_VERSION}", errors)

    meta = data.get("meta", {})
    _require(isinstance(meta, dict) and isinstance(meta.get("created"), str),
             "meta.created (ISO timestamp) missing", errors)

    steps = data.get("steps", {})
    if not isinstance(steps, dict):
        return errors + ["steps section missing"]

    # -- intrinsics --
    intr = steps.get("intrinsics")
    if intr is None:
        errors.append("step 'intrinsics' missing -- run: ecovision-calibrate intrinsics")
    else:
        for k in ("fx", "fy", "cx0", "cy0"):
            _require(_is_num(intr.get(k)) and intr.get(k, 0) > 0 if k in ("fx", "fy")
                     else _is_num(intr.get(k)),
                     f"intrinsics.{k} missing or invalid", errors)
        dist = intr.get("dist_coeffs", [])
        _require(isinstance(dist, list) and all(_is_num(d) for d in dist),
                 "intrinsics.dist_coeffs must be a list of numbers", errors)
        rpe = intr.get("reprojection_error_px")
        _require(_is_num(rpe) and rpe < 1.0,
                 "intrinsics.reprojection_error_px missing or >= 1.0 px (recalibrate)",
                 errors)
        _require(_is_num(intr.get("image_width")) and _is_num(intr.get("image_height")),
                 "intrinsics.image_width/height missing", errors)

    # -- nozzle offset --
    noz = steps.get("nozzle_offset")
    if noz is None:
        errors.append("step 'nozzle_offset' missing -- run: ecovision-calibrate offset")
    else:
        off = noz.get("offset_m")
        _require(isinstance(off, list) and len(off) == 3 and all(_is_num(v) for v in off),
                 "nozzle_offset.offset_m must be [x, y, z] meters (camera frame)", errors)
        rpy = noz.get("camera_mount_rpy_deg", [0, 0, 0])
        _require(isinstance(rpy, list) and len(rpy) == 3 and all(_is_num(v) for v in rpy),
                 "nozzle_offset.camera_mount_rpy_deg must be [roll, pitch, yaw] deg", errors)

    # -- impact map --
    imp = steps.get("impact_map")
    if imp is None:
        errors.append("step 'impact_map' missing -- run: ecovision-calibrate impact")
    else:
        pts = imp.get("points")
        if not isinstance(pts, list) or len(pts) < 2:
            errors.append("impact_map.points needs >= 2 distances (e.g. 0.30 and 0.60 m)")
        else:
            for i, pt in enumerate(pts):
                ok = (isinstance(pt, dict)
                      and _is_num(pt.get("distance_m")) and pt["distance_m"] > 0
                      and _is_num(pt.get("u")) and _is_num(pt.get("v"))
                      and _is_num(pt.get("dispersion_radius_px")))
                _require(ok, f"impact_map.points[{i}] malformed "
                             "(need distance_m, u, v, dispersion_radius_px)", errors)

    # -- depth --
    dep = steps.get("depth")
    if dep is None:
        errors.append("step 'depth' missing -- run: ecovision-calibrate depth")
    else:
        _require(_is_num(dep.get("target_size_m")) and dep.get("target_size_m", 0) > 0,
                 "depth.target_size_m missing", errors)
        _require(_is_num(dep.get("size_scale")) and dep.get("size_scale", 0) > 0,
                 "depth.size_scale missing (fit from depth step)", errors)

    # -- optional steps: validate shape only if present --
    lat = steps.get("latency")
    if lat is not None:
        _require(_is_num(lat.get("total_latency_s")) and lat["total_latency_s"] >= 0,
                 "latency.total_latency_s invalid", errors)
    val = steps.get("validation")
    if val is not None:
        _require(isinstance(val.get("passed"), bool), "validation.passed missing", errors)

    return errors


# --------------------------------------------------------------------------
# Calibration object used by the runtime
# --------------------------------------------------------------------------

@dataclass
class Calibration:
    """Validated calibration loaded from calibration.yaml."""

    fx: float
    fy: float
    cx0: float
    cy0: float
    dist_coeffs: list[float]
    image_width: int
    image_height: int
    nozzle_offset_m: tuple[float, float, float]     # camera frame, meters
    camera_mount_rpy_deg: tuple[float, float, float]
    impact_points: list[dict]                       # sorted by distance_m
    target_size_m: float
    size_scale: float                               # Z = size_scale * fx * size_m / px
    total_latency_s: float
    created: str
    raw: dict = field(repr=False, default_factory=dict)

    @property
    def min_calibrated_distance_m(self) -> float:
        return self.impact_points[0]["distance_m"]

    @property
    def max_calibrated_distance_m(self) -> float:
        return self.impact_points[-1]["distance_m"]

    @classmethod
    def from_dict(cls, data: dict) -> "Calibration":
        errors = validate_calibration_dict(data)
        if errors:
            raise CalibrationError(
                "calibration invalid:\n  - " + "\n  - ".join(errors))
        s = data["steps"]
        intr, noz, imp, dep = (s["intrinsics"], s["nozzle_offset"],
                               s["impact_map"], s["depth"])
        pts = sorted(imp["points"], key=lambda p: p["distance_m"])
        lat = s.get("latency") or {}
        return cls(
            fx=float(intr["fx"]), fy=float(intr["fy"]),
            cx0=float(intr["cx0"]), cy0=float(intr["cy0"]),
            dist_coeffs=[float(d) for d in intr.get("dist_coeffs", [])],
            image_width=int(intr["image_width"]),
            image_height=int(intr["image_height"]),
            nozzle_offset_m=tuple(float(v) for v in noz["offset_m"]),
            camera_mount_rpy_deg=tuple(float(v) for v in
                                       noz.get("camera_mount_rpy_deg", [0, 0, 0])),
            impact_points=pts,
            target_size_m=float(dep["target_size_m"]),
            size_scale=float(dep["size_scale"]),
            total_latency_s=float(lat.get("total_latency_s", 0.0)),
            created=data["meta"]["created"],
            raw=data,
        )


def load_calibration(path: str | Path,
                     max_age_days: int = DEFAULT_MAX_CALIBRATION_AGE_DAYS,
                     ) -> Calibration:
    """Load + validate calibration; raise CalibrationError if unusable."""
    p = Path(path)
    if not p.exists():
        raise CalibrationError(
            f"no calibration at {p} -- run 'ecovision-calibrate' first. "
            "The targeting loop will not start without calibration.")
    try:
        data = yaml.safe_load(p.read_text())
    except yaml.YAMLError as e:
        raise CalibrationError(f"calibration file unreadable: {e}") from e
    cal = Calibration.from_dict(data)

    created = _dt.datetime.fromisoformat(cal.created)
    if created.tzinfo is None:
        created = created.replace(tzinfo=_dt.timezone.utc)
    age = _dt.datetime.now(_dt.timezone.utc) - created
    if age.days > max_age_days:
        raise CalibrationError(
            f"calibration is {age.days} days old (max {max_age_days}). "
            "Camera/nozzle geometry drifts with rebuilds -- recalibrate.")
    return cal


def load_app_config(path: str | Path | None = "config.yaml") -> AppConfig:
    return AppConfig.from_file(path)


def save_calibration_atomic(data: dict, path: str | Path) -> None:
    """Write calibration atomically (tmp file + rename). Never truncates the
    existing good file if the write dies halfway."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=p.parent, prefix=".cal_", suffix=".yaml")
    try:
        with os.fdopen(fd, "w") as f:
            yaml.safe_dump(data, f, sort_keys=False)
        os.replace(tmp, p)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
