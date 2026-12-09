# MIT License -- see LICENSE file.
"""SEARCH -> ACQUIRE -> ALIGN -> STABLE -> SPRAY -> COOLDOWN -> SEARCH.

Matches the project's mission design (orbit scan pauses on detect, aligns,
sprays, resumes). This class is deliberately pure orchestration: geometry,
control, spray, and MAVLink are injected, so the whole machine runs -- and
is unit-tested -- on a bench with a fake link and dry-fire pump.

Failsafe behavior (any state):
* MAVLink heartbeat stale        -> HOLD: zero velocity once, stop commanding
* FC leaves GUIDED (failsafe/op) -> stop commanding entirely, back to SEARCH
* target lost > timeout          -> zero velocity, back to SEARCH
* displacement budget exceeded   -> zero velocity, back to SEARCH
* depth missing / out of calibrated impact range -> never fire
"""

from __future__ import annotations

import enum
import time

from ..config import AppConfig, Calibration
from ..control.controller import AlignController, DisplacementBudgetExceeded
from ..detection.obb import OBBDetection
from ..geometry.depth import estimate_depth_from_size, DepthEstimate
from ..geometry.transforms import body_error_from_pixel
from ..spray.aimpoint import aim_point_for_distance


class State(enum.Enum):
    SEARCH = "SEARCH"
    ACQUIRE = "ACQUIRE"
    ALIGN = "ALIGN"
    STABLE = "STABLE"
    SPRAY = "SPRAY"
    COOLDOWN = "COOLDOWN"


class TargetingStateMachine:
    def __init__(self, cfg: AppConfig, cal: Calibration, link, pump, log=None):
        self.cfg = cfg
        self.cal = cal
        self.link = link
        self.pump = pump
        self.log = log
        self.state = State.SEARCH
        self.controller = AlignController(
            kp_forward=cfg.kp_forward,
            kp_lateral=cfg.kp_lateral,
            kp_vertical=cfg.kp_vertical,
            max_velocity_ms=cfg.max_velocity_ms,
            max_step_m=cfg.max_step_m,
            max_total_displacement_m=cfg.max_total_displacement_m,
            control_rate_hz=cfg.control_rate_hz,
        )
        self._stable_frames = 0
        self._last_seen_monotonic: float | None = None
        self._cooldown_until: float | None = None

    # ------------------------------------------------------------------
    def _transition(self, new: State, reason: str):
        if new is not self.state:
            if self.log:
                self.log.event("state", frm=self.state.value, to=new.value,
                               reason=reason)
            old = self.state
            self.state = new
            # New displacement budget only on a fresh acquisition -- NOT on
            # STABLE->ALIGN bounces, or the budget guard could be defeated.
            if new is State.ALIGN and old is State.ACQUIRE:
                self.controller.reset()
            if new is not State.STABLE and new is not State.SPRAY:
                self._stable_frames = 0

    def _hold_and_search(self, reason: str):
        self.link.send_hold()
        self._transition(State.SEARCH, reason)

    # ------------------------------------------------------------------
    def depth_for(self, det: OBBDetection) -> DepthEstimate:
        """Rangefinder if the FC exposes one, else monocular size estimate."""
        rf = self.link.read_rangefinder_m()
        if rf is not None and rf > 0:
            return DepthEstimate(z_m=rf, z_min_m=rf * 0.95, z_max_m=rf * 1.05,
                                 source="rangefinder")
        return estimate_depth_from_size(
            pixel_long_side=det.long_side_px,
            box_angle_rad=det.long_axis_angle,
            fx=self.cal.fx, fy=self.cal.fy,
            target_size_m=self.cal.target_size_m,
            size_scale=self.cal.size_scale,
            rel_error=self.cfg.target_size_rel_error,
        )

    # ------------------------------------------------------------------
    def step(self, det: OBBDetection | None, now: float | None = None) -> State:
        """Advance one frame. ``det`` is the best above-threshold detection
        of the target class this frame (or None). Returns the new state."""
        now = time.monotonic() if now is None else now

        # ---- global failsafes, checked before anything else ----
        if not self.link.heartbeat_ok(self.cfg.heartbeat_timeout_s):
            self.link.send_hold()
            self._transition(State.SEARCH, "heartbeat lost")
            return self.state
        if not self.link.in_guided_mode():
            # FC failsafe (RTL/LAND) or operator took over: never fight it,
            # never fire, don't even send zero-velocity into another mode.
            self._transition(State.SEARCH, "FC not in GUIDED")
            return self.state

        if det is not None:
            self._last_seen_monotonic = now
        lost = (self._last_seen_monotonic is not None
                and (now - self._last_seen_monotonic)
                > self.cfg.target_lost_timeout_s)

        # ---- per-state logic ----
        if self.state is State.SEARCH:
            if det is not None:
                self._transition(State.ACQUIRE, "target detected")
            return self.state

        if self.state is State.ACQUIRE:
            if det is None:
                if lost:
                    self._transition(State.SEARCH, "target lost in ACQUIRE")
                return self.state
            self._transition(State.ALIGN, "target confirmed")
            # fall through to ALIGN handling on the next frame
            return self.state

        if self.state in (State.ALIGN, State.STABLE):
            if det is None:
                if lost:
                    self._hold_and_search("target lost")
                return self.state
            return self._align_step(det)

        if self.state is State.SPRAY:
            # single-shot state: fire (or dry-fire) then cool down
            fired = self.pump.fire()
            self._cooldown_until = now + self.cfg.spray_cooldown_s
            self._transition(State.COOLDOWN,
                             "sprayed" if fired else "fire blocked")
            return self.state

        if self.state is State.COOLDOWN:
            if self._cooldown_until is not None and now >= self._cooldown_until:
                self._transition(State.SEARCH, "cooldown complete")
            return self.state

        return self.state

    # ------------------------------------------------------------------
    def _align_step(self, det: OBBDetection) -> State:
        cfg, cal = self.cfg, self.cal
        depth = self.depth_for(det)

        aim = aim_point_for_distance(cal.impact_points, depth.z_m)
        if aim is None:
            # outside calibrated impact range: still allowed to MOVE toward
            # standoff (using the standoff-distance aim point clamped to the
            # nearest calibrated entry), but firing stays locked out.
            z_clamped = min(max(depth.z_m, cal.min_calibrated_distance_m),
                            cal.max_calibrated_distance_m)
            aim = aim_point_for_distance(cal.impact_points, z_clamped)
            fire_allowed = False
        else:
            # best estimate is inside the calibrated impact range -> firing
            # is permitted. (The full error band is logged; requiring the
            # whole band in-range would forbid firing exactly at the
            # calibrated standoff, since the band always straddles it.)
            fire_allowed = True
        aim_u, aim_v, dispersion_px = aim

        err_body = body_error_from_pixel(
            u=det.cx, v=det.cy, aim_u=aim_u, aim_v=aim_v,
            z=depth.z_m,
            fx=cal.fx, fy=cal.fy, cx0=cal.cx0, cy0=cal.cy0,
            dist_coeffs=cal.dist_coeffs,
            mount_rpy_deg=cal.camera_mount_rpy_deg,
            standoff_m=cfg.standoff_m,
        )

        try:
            cmd = self.controller.compute(err_body)
        except DisplacementBudgetExceeded as e:
            if self.log:
                self.log.event("abort", reason=str(e))
            self._hold_and_search("displacement budget exceeded")
            return self.state

        if self.log:
            self.log.event(
                "align",
                det_u=det.cx, det_v=det.cy, conf=det.confidence,
                z_m=depth.z_m, z_src=depth.source,
                aim_u=aim_u, aim_v=aim_v,
                err_fwd=cmd.body_error_m[0], err_right=cmd.body_error_m[1],
                err_down=cmd.body_error_m[2],
                vx=cmd.vx, vy=cmd.vy, vz=cmd.vz, clamped=cmd.clamped,
                fire_allowed=fire_allowed,
            )
        self.link.send_body_velocity(cmd.vx, cmd.vy, cmd.vz)

        # ---- in-tolerance check ----
        px_err = ((det.cx - aim_u) ** 2 + (det.cy - aim_v) ** 2) ** 0.5
        standoff_err = abs(depth.z_m - cfg.standoff_m)
        in_tol = (px_err <= cfg.aim_tolerance_px
                  and standoff_err <= cfg.standoff_tolerance_m
                  and det.confidence >= cfg.confidence_threshold
                  and fire_allowed)

        if in_tol:
            self._stable_frames += 1
            self._transition(State.STABLE, "in tolerance")
            if self._stable_frames >= cfg.stable_frames_required:
                ok, reason = self.pump.can_fire()
                if ok:
                    self.link.send_hold()   # freeze before firing
                    self._transition(State.SPRAY, "stable N frames")
                elif self.log:
                    self.log.event("fire_blocked", reason=reason)
        else:
            self._stable_frames = 0
            self._transition(State.ALIGN, "out of tolerance")
        return self.state
