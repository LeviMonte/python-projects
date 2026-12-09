# MIT License -- see LICENSE file.
"""Closed-loop alignment controller.

P controller on the body-frame error (from geometry.body_error_from_pixel),
emitting small clamped velocity setpoints each detection frame. No open-loop
jumps: every command is a nudge, re-derived from the newest detection, so
errors in depth or calibration converge out instead of compounding.

Hard clamps (all from config, enforced every cycle):
* per-axis velocity clamp
* implied per-step displacement clamp
* max total displacement from the ACQUIRE point (integrated commanded motion)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ControlCommand:
    """One velocity setpoint (body FRD frame, m/s) + bookkeeping."""

    vx: float
    vy: float
    vz: float
    clamped: bool
    body_error_m: tuple[float, float, float]

    def as_tuple(self) -> tuple[float, float, float]:
        return self.vx, self.vy, self.vz


class DisplacementBudgetExceeded(Exception):
    """Commanded motion since ACQUIRE exceeded the safety budget."""


class AlignController:
    def __init__(self,
                 kp_forward: float, kp_lateral: float, kp_vertical: float,
                 max_velocity_ms: float,
                 max_step_m: float,
                 max_total_displacement_m: float,
                 control_rate_hz: float):
        self.kp = np.array([kp_forward, kp_lateral, kp_vertical])
        self.max_v = float(max_velocity_ms)
        self.max_step = float(max_step_m)
        self.max_total = float(max_total_displacement_m)
        self.dt = 1.0 / float(control_rate_hz)
        self._commanded_displacement = 0.0

    def reset(self):
        """Call on entering ALIGN (new ACQUIRE point = new budget)."""
        self._commanded_displacement = 0.0

    @property
    def commanded_displacement_m(self) -> float:
        return self._commanded_displacement

    def compute(self, body_error_m: np.ndarray) -> ControlCommand:
        """Body-frame error (m) -> clamped velocity setpoint (m/s).

        Raises DisplacementBudgetExceeded when integrated commanded motion
        passes the configured budget -- caller must stop commanding and hold.
        """
        err = np.asarray(body_error_m, dtype=float)
        v = self.kp * err
        clamped = False

        # per-axis velocity clamp
        if np.any(np.abs(v) > self.max_v):
            v = np.clip(v, -self.max_v, self.max_v)
            clamped = True

        # implied per-step displacement clamp (velocity * control period)
        step = np.linalg.norm(v) * self.dt
        if step > self.max_step:
            v = v * (self.max_step / step)
            step = self.max_step
            clamped = True

        self._commanded_displacement += step
        if self._commanded_displacement > self.max_total:
            raise DisplacementBudgetExceeded(
                f"commanded {self._commanded_displacement:.2f} m since ACQUIRE "
                f"(budget {self.max_total} m)")

        return ControlCommand(vx=float(v[0]), vy=float(v[1]), vz=float(v[2]),
                              clamped=clamped,
                              body_error_m=tuple(float(e) for e in err))
