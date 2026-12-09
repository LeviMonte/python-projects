# MIT License -- see LICENSE file.
"""Aim-point interpolation + alignment controller clamp tests."""

import numpy as np
import pytest

from ecovision_targeting.control.controller import (
    AlignController,
    DisplacementBudgetExceeded,
)
from ecovision_targeting.spray.aimpoint import aim_point_for_distance

POINTS = [
    {"distance_m": 0.30, "u": 900.0, "v": 600.0, "dispersion_radius_px": 10.0},
    {"distance_m": 0.90, "u": 960.0, "v": 540.0, "dispersion_radius_px": 30.0},
]


class TestAimPoint:
    def test_exact_endpoints(self):
        assert aim_point_for_distance(POINTS, 0.30) == (900.0, 600.0, 10.0)
        assert aim_point_for_distance(POINTS, 0.90) == (960.0, 540.0, 30.0)

    def test_midpoint_interpolation(self):
        # t = (0.6-0.3)/(0.9-0.3) = 0.5 -> (930, 570, 20)
        u, v, r = aim_point_for_distance(POINTS, 0.60)
        assert (u, v, r) == pytest.approx((930.0, 570.0, 20.0))

    def test_out_of_range_returns_none(self):
        assert aim_point_for_distance(POINTS, 0.29) is None
        assert aim_point_for_distance(POINTS, 0.91) is None
        assert aim_point_for_distance([], 0.5) is None


def make_controller(**over):
    kw = dict(kp_forward=1.0, kp_lateral=1.0, kp_vertical=1.0,
              max_velocity_ms=0.25, max_step_m=0.20,
              max_total_displacement_m=2.0, control_rate_hz=5.0)
    kw.update(over)
    return AlignController(**kw)


class TestAlignController:
    def test_proportional_unclamped(self):
        c = make_controller()
        cmd = c.compute(np.array([0.1, 0.2, -0.05]))
        assert cmd.as_tuple() == pytest.approx((0.1, 0.2, -0.05))
        assert not cmd.clamped

    def test_velocity_clamp(self):
        c = make_controller()
        cmd = c.compute(np.array([1.0, 0.0, 0.0]))
        assert cmd.vx == pytest.approx(0.25)
        assert cmd.clamped

    def test_step_clamp(self):
        # rate 1 Hz -> dt = 1 s; v (0.25,0.25,0.25) -> step 0.433 m > 0.2
        c = make_controller(control_rate_hz=1.0)
        cmd = c.compute(np.array([0.25, 0.25, 0.25]))
        step = np.linalg.norm(cmd.as_tuple()) * 1.0
        assert step == pytest.approx(0.20)
        assert cmd.clamped

    def test_displacement_budget(self):
        # each step commands 0.25 m/s at 5 Hz -> 0.05 m/step; budget 0.2 m
        # -> 4 steps ok, 5th raises
        c = make_controller(max_total_displacement_m=0.2)
        err = np.array([1.0, 0.0, 0.0])
        for _ in range(4):
            c.compute(err)
        with pytest.raises(DisplacementBudgetExceeded):
            c.compute(err)

    def test_reset_restores_budget(self):
        c = make_controller(max_total_displacement_m=0.2)
        err = np.array([1.0, 0.0, 0.0])
        for _ in range(4):
            c.compute(err)
        c.reset()
        c.compute(err)  # no raise
