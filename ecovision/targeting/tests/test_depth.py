# MIT License -- see LICENSE file.
"""Depth estimation tests -- hand-computed expected values."""

import math

import pytest

from ecovision_targeting.geometry.depth import (
    DepthEstimate,
    estimate_depth_from_size,
    fit_size_scale,
)


class TestMonocularDepth:
    def test_hand_computed_axis_aligned(self):
        # Z = size * fx / px = 0.025 * 1000 / 100 = 0.25 m
        d = estimate_depth_from_size(100.0, 0.0, 1000.0, 1000.0, 0.025)
        assert d.z_m == pytest.approx(0.25)
        assert d.source == "mono_size"

    def test_error_band(self):
        d = estimate_depth_from_size(100.0, 0.0, 1000.0, 1000.0, 0.025,
                                     rel_error=0.30)
        assert d.z_min_m == pytest.approx(0.25 * 0.7)
        assert d.z_max_m == pytest.approx(0.25 * 1.3)

    def test_size_scale_applied(self):
        d = estimate_depth_from_size(100.0, 0.0, 1000.0, 1000.0, 0.025,
                                     size_scale=1.2)
        assert d.z_m == pytest.approx(0.30)

    def test_square_pixels_angle_invariant(self):
        # fx == fy -> effective focal is fx for ANY box angle
        for a in (0.0, 0.3, math.pi / 4, math.pi / 2):
            d = estimate_depth_from_size(100.0, a, 1000.0, 1000.0, 0.025)
            assert d.z_m == pytest.approx(0.25), f"angle {a}"

    def test_vertical_box_uses_fy(self):
        # long axis vertical (angle 90 deg): f_eff = fy = 500
        # Z = 0.025 * 500 / 100 = 0.125
        d = estimate_depth_from_size(100.0, math.pi / 2, 1000.0, 500.0, 0.025)
        assert d.z_m == pytest.approx(0.125)

    def test_rejects_bad_pixel_size(self):
        with pytest.raises(ValueError):
            estimate_depth_from_size(0.0, 0.0, 1000.0, 1000.0, 0.025)


class TestWithin:
    def test_band_inside(self):
        d = DepthEstimate(0.5, 0.4, 0.6, "mono_size")
        assert d.within(0.3, 0.9)
        assert not d.within(0.45, 0.9)   # lower bound sticks out
        assert not d.within(0.3, 0.55)   # upper bound sticks out


class TestFitSizeScale:
    def test_perfect_pinhole(self):
        # samples generated with scale exactly 1.0
        fx, size = 1000.0, 0.025
        samples = [(size * fx / px, px) for px in (50.0, 100.0, 200.0)]
        assert fit_size_scale(samples, fx, size) == pytest.approx(1.0)

    def test_recovers_known_scale(self):
        fx, size, true_scale = 1000.0, 0.025, 1.25
        samples = [(true_scale * size * fx / px, px)
                   for px in (60.0, 90.0, 150.0)]
        assert fit_size_scale(samples, fx, size) == pytest.approx(true_scale)

    def test_empty_raises(self):
        with pytest.raises(ValueError):
            fit_size_scale([], 1000.0, 0.025)
