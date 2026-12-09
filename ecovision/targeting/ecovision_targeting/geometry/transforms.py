# MIT License -- see LICENSE file.
"""Pixel -> angle -> 3D camera vector -> body frame transforms.

Pure numpy (no OpenCV dependency) so the math is unit-testable anywhere.
All functions are small and explicit on purpose: this is the part of the
system that must be provably correct before it commands a real aircraft.
"""

from __future__ import annotations

import math

import numpy as np

# Nominal rotation, forward-facing camera on an FRD body:
#   body_x (forward) = cam_z (optical axis)
#   body_y (right)   = cam_x (image right)
#   body_z (down)    = cam_y (image down)
CAM_TO_BODY_NOMINAL = np.array([
    [0.0, 0.0, 1.0],
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
])


def rpy_deg_to_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Rotation matrix from roll/pitch/yaw in degrees (ZYX order: R=Rz@Ry@Rx).

    Used for the small camera-mount misalignment measured in calibration.
    """
    r, p, y = (math.radians(a) for a in (roll, pitch, yaw))
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def undistort_pixel(u: float, v: float,
                    fx: float, fy: float, cx0: float, cy0: float,
                    dist_coeffs: list[float] | None,
                    iterations: int = 8) -> tuple[float, float]:
    """Remove lens distortion from a pixel coordinate.

    Plumb-bob model (k1, k2, p1, p2[, k3]) -- same convention as OpenCV.
    Iterative inversion in normalized coordinates. With no/zero coefficients
    this is an exact no-op. Returns the corrected pixel coordinate.
    """
    if not dist_coeffs or not any(dist_coeffs):
        return u, v
    k = list(dist_coeffs) + [0.0] * (5 - len(dist_coeffs))
    k1, k2, p1, p2, k3 = k[:5]

    # normalized distorted coords
    xd = (u - cx0) / fx
    yd = (v - cy0) / fy
    x, y = xd, yd
    for _ in range(iterations):
        r2 = x * x + y * y
        radial = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 ** 3
        dx = 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        dy = p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
        x = (xd - dx) / radial
        y = (yd - dy) / radial
    return x * fx + cx0, y * fy + cy0


def pixel_to_angles(u: float, v: float,
                    fx: float, fy: float, cx0: float, cy0: float,
                    dist_coeffs: list[float] | None = None,
                    ) -> tuple[float, float]:
    """Pixel -> angular offset (radians) from the optical axis.

    Returns (angle_x, angle_y):
      angle_x > 0 -> target is RIGHT of the optical axis
      angle_y > 0 -> target is BELOW the optical axis (image +y is down)
    """
    u, v = undistort_pixel(u, v, fx, fy, cx0, cy0, dist_coeffs)
    angle_x = math.atan2(u - cx0, fx)
    angle_y = math.atan2(v - cy0, fy)
    return angle_x, angle_y


def angles_to_camera_vector(angle_x: float, angle_y: float, z: float,
                            ) -> np.ndarray:
    """Angular offset + depth -> 3D point in the CAMERA frame (meters).

    X = Z*tan(ax) (right), Y = Z*tan(ay) (down), Z = depth along optical axis.
    """
    if z <= 0:
        raise ValueError(f"depth must be positive, got {z}")
    return np.array([z * math.tan(angle_x), z * math.tan(angle_y), z])


def camera_to_body(p_cam: np.ndarray,
                   mount_rpy_deg: tuple[float, float, float] = (0, 0, 0),
                   ) -> np.ndarray:
    """CAMERA-frame point -> BODY (FRD) frame.

    Applies the mount-misalignment rotation (in the camera frame), then the
    nominal forward-facing camera->body axis remap. Translation to the nozzle
    happens separately (aim-point mapping handles nozzle geometry in pixel
    space; the lever arm is used by the depth/validation steps).
    """
    r_mount = rpy_deg_to_matrix(*mount_rpy_deg)
    return CAM_TO_BODY_NOMINAL @ (r_mount @ np.asarray(p_cam, dtype=float))


def body_error_from_pixel(u: float, v: float,
                          aim_u: float, aim_v: float,
                          z: float,
                          fx: float, fy: float, cx0: float, cy0: float,
                          dist_coeffs: list[float] | None = None,
                          mount_rpy_deg: tuple[float, float, float] = (0, 0, 0),
                          standoff_m: float = 0.30,
                          ) -> np.ndarray:
    """The controller's core transform: detection pixel -> body-frame error.

    Computes where the target is (3D, camera frame, from its pixel + depth),
    where we WANT it to be (the calibrated aim point at the same depth --
    i.e. the pixel the nozzle actually hits -- pushed to the desired standoff
    distance), and returns (target - desired) in the BODY frame, meters.

    A positive body-x error means the target is farther than standoff ->
    the drone should move forward. Positive body-y -> target is to the
    right -> move right. Positive body-z -> target is below -> move down.
    Feeding this error to a P controller as a velocity command drives all
    three to zero simultaneously.
    """
    ax_t, ay_t = pixel_to_angles(u, v, fx, fy, cx0, cy0, dist_coeffs)
    p_target_cam = angles_to_camera_vector(ax_t, ay_t, z)

    ax_a, ay_a = pixel_to_angles(aim_u, aim_v, fx, fy, cx0, cy0, dist_coeffs)
    p_desired_cam = angles_to_camera_vector(ax_a, ay_a, standoff_m)

    err_cam = p_target_cam - p_desired_cam
    return camera_to_body(err_cam, mount_rpy_deg)
