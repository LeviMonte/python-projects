# MIT License -- see LICENSE file.
"""Geometry transform tests -- all expected values hand-computed."""

import math

import numpy as np
import pytest

from ecovision_targeting.geometry.transforms import (
    CAM_TO_BODY_NOMINAL,
    angles_to_camera_vector,
    body_error_from_pixel,
    camera_to_body,
    pixel_to_angles,
    rpy_deg_to_matrix,
    undistort_pixel,
)

FX = FY = 1000.0
CX0, CY0 = 960.0, 540.0


class TestPixelToAngles:
    def test_principal_point_is_zero_angle(self):
        ax, ay = pixel_to_angles(CX0, CY0, FX, FY, CX0, CY0)
        assert ax == pytest.approx(0.0)
        assert ay == pytest.approx(0.0)

    def test_100px_right(self):
        # atan2(100, 1000) = atan(0.1) = 0.09966865... rad
        ax, ay = pixel_to_angles(1060.0, 540.0, FX, FY, CX0, CY0)
        assert ax == pytest.approx(math.atan(0.1), abs=1e-12)
        assert ay == pytest.approx(0.0)

    def test_50px_up_is_negative_y_angle(self):
        # image +y is down, so 50 px up -> negative angle_y = -atan(0.05)
        ax, ay = pixel_to_angles(960.0, 490.0, FX, FY, CX0, CY0)
        assert ax == pytest.approx(0.0)
        assert ay == pytest.approx(-math.atan(0.05), abs=1e-12)

    def test_different_fx_fy(self):
        # fx=800: atan2(80, 800) = atan(0.1); fy=400: atan2(-40,400)=-atan(0.1)
        ax, ay = pixel_to_angles(1040.0, 500.0, 800.0, 400.0, CX0, CY0)
        assert ax == pytest.approx(math.atan(0.1), abs=1e-12)
        assert ay == pytest.approx(-math.atan(0.1), abs=1e-12)


class TestAnglesToCameraVector:
    def test_on_axis(self):
        v = angles_to_camera_vector(0.0, 0.0, 2.5)
        np.testing.assert_allclose(v, [0.0, 0.0, 2.5])

    def test_hand_computed(self):
        # ax = atan(0.1) -> X = Z*tan(ax) = 2.0 * 0.1 = 0.2 exactly
        # ay = -atan(0.05) -> Y = 2.0 * -0.05 = -0.1 exactly
        v = angles_to_camera_vector(math.atan(0.1), -math.atan(0.05), 2.0)
        np.testing.assert_allclose(v, [0.2, -0.1, 2.0], atol=1e-12)

    def test_rejects_nonpositive_depth(self):
        with pytest.raises(ValueError):
            angles_to_camera_vector(0.0, 0.0, 0.0)
        with pytest.raises(ValueError):
            angles_to_camera_vector(0.0, 0.0, -1.0)


class TestCameraToBody:
    def test_nominal_axis_remap(self):
        # cam (right=0.2, down=-0.1, fwd=2.0) -> body (fwd=2.0, right=0.2,
        # down=-0.1)
        b = camera_to_body(np.array([0.2, -0.1, 2.0]))
        np.testing.assert_allclose(b, [2.0, 0.2, -0.1], atol=1e-12)

    def test_nominal_matrix_is_rotation(self):
        r = CAM_TO_BODY_NOMINAL
        np.testing.assert_allclose(r @ r.T, np.eye(3), atol=1e-12)
        assert np.linalg.det(r) == pytest.approx(1.0)

    def test_mount_yaw_90(self):
        # 90 deg yaw about camera z rotates cam-x into cam-y:
        # cam (1,0,0) --yaw90--> (0,1,0) --nominal--> body (0,0,1)
        b = camera_to_body(np.array([1.0, 0.0, 0.0]), mount_rpy_deg=(0, 0, 90))
        np.testing.assert_allclose(b, [0.0, 0.0, 1.0], atol=1e-12)


class TestRpyMatrix:
    def test_identity(self):
        np.testing.assert_allclose(rpy_deg_to_matrix(0, 0, 0), np.eye(3),
                                   atol=1e-12)

    def test_roll_90(self):
        # roll about x: y -> z
        v = rpy_deg_to_matrix(90, 0, 0) @ np.array([0.0, 1.0, 0.0])
        np.testing.assert_allclose(v, [0.0, 0.0, 1.0], atol=1e-12)

    def test_pitch_90(self):
        # pitch about y: z -> x
        v = rpy_deg_to_matrix(0, 90, 0) @ np.array([0.0, 0.0, 1.0])
        np.testing.assert_allclose(v, [1.0, 0.0, 0.0], atol=1e-12)


class TestUndistort:
    def test_no_coeffs_is_noop(self):
        assert undistort_pixel(1234.5, 678.9, FX, FY, CX0, CY0, None) == \
            (1234.5, 678.9)
        assert undistort_pixel(1234.5, 678.9, FX, FY, CX0, CY0,
                               [0, 0, 0, 0, 0]) == (1234.5, 678.9)

    def test_round_trip(self):
        # forward-distort a known point with the plumb-bob model, then check
        # undistort_pixel inverts it
        k1, k2, p1, p2, k3 = -0.2, 0.05, 0.001, -0.0005, 0.0
        x, y = 0.10, 0.05  # true normalized coords
        r2 = x * x + y * y
        radial = 1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
        xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
        u_dist, v_dist = xd * FX + CX0, yd * FY + CY0

        u, v = undistort_pixel(u_dist, v_dist, FX, FY, CX0, CY0,
                               [k1, k2, p1, p2, k3])
        assert u == pytest.approx(x * FX + CX0, abs=1e-6)
        assert v == pytest.approx(y * FY + CY0, abs=1e-6)


class TestBodyErrorFromPixel:
    ARGS = dict(fx=FX, fy=FY, cx0=CX0, cy0=CY0, dist_coeffs=None,
                mount_rpy_deg=(0, 0, 0), standoff_m=0.30)

    def test_zero_when_on_aim_at_standoff(self):
        err = body_error_from_pixel(900.0, 600.0, 900.0, 600.0, 0.30,
                                    **self.ARGS)
        np.testing.assert_allclose(err, [0, 0, 0], atol=1e-12)

    def test_target_right_of_aim(self):
        # aim at principal point; target 100 px right at z=0.3:
        # X = 0.3 * tan(atan(0.1)) = 0.03 m -> body-y (right) = +0.03
        err = body_error_from_pixel(1060.0, 540.0, CX0, CY0, 0.30, **self.ARGS)
        np.testing.assert_allclose(err, [0.0, 0.03, 0.0], atol=1e-12)

    def test_target_below_aim(self):
        # 200 px below at z=0.3 -> Y = 0.3*0.2 = 0.06 -> body-z (down) = +0.06
        err = body_error_from_pixel(960.0, 740.0, CX0, CY0, 0.30, **self.ARGS)
        np.testing.assert_allclose(err, [0.0, 0.0, 0.06], atol=1e-12)

    def test_target_too_far(self):
        # on aim axis but at 0.5 m vs 0.3 standoff -> body-x (fwd) = +0.2
        err = body_error_from_pixel(CX0, CY0, CX0, CY0, 0.50, **self.ARGS)
        np.testing.assert_allclose(err, [0.2, 0.0, 0.0], atol=1e-12)

    def test_combined_hand_computed(self):
        # aim at (1000, 500); target at (900, 600), z = 0.6, standoff 0.3.
        # target angles: ax=atan(-0.06/1) -> X=0.6*(-0.06)=-0.036
        #                ay=atan(0.06)    -> Y=0.6*0.06 = 0.036
        # desired (aim@standoff): ax=atan(0.04)->X=0.3*0.04=0.012
        #                         ay=atan(-0.04)->Y=0.3*-0.04=-0.012
        # err_cam = (-0.048, 0.048, 0.3) -> body (0.3, -0.048, 0.048)
        err = body_error_from_pixel(900.0, 600.0, 1000.0, 500.0, 0.60,
                                    **self.ARGS)
        np.testing.assert_allclose(err, [0.3, -0.048, 0.048], atol=1e-12)
