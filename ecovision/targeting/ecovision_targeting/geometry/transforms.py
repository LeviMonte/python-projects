from __future__ import annotations

import math

import numpy as np

CAM_TO_BODY_NOMINAL = np.array([
    [0.0, 0.0, 1.0],
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
])


def rpy_deg_to_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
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
    if not dist_coeffs or not any(dist_coeffs):
        return u, v
    k = list(dist_coeffs) + [0.0] * (5 - len(dist_coeffs))
    k1, k2, p1, p2, k3 = k[:5]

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
    u, v = undistort_pixel(u, v, fx, fy, cx0, cy0, dist_coeffs)
    angle_x = math.atan2(u - cx0, fx)
    angle_y = math.atan2(v - cy0, fy)
    return angle_x, angle_y


def angles_to_camera_vector(angle_x: float, angle_y: float, z: float,
                            ) -> np.ndarray:
    if z <= 0:
        raise ValueError(f"depth must be positive, got {z}")
    return np.array([z * math.tan(angle_x), z * math.tan(angle_y), z])


def camera_to_body(p_cam: np.ndarray,
                   mount_rpy_deg: tuple[float, float, float] = (0, 0, 0),
                   ) -> np.ndarray:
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
    ax_t, ay_t = pixel_to_angles(u, v, fx, fy, cx0, cy0, dist_coeffs)
    p_target_cam = angles_to_camera_vector(ax_t, ay_t, z)

    ax_a, ay_a = pixel_to_angles(aim_u, aim_v, fx, fy, cx0, cy0, dist_coeffs)
    p_desired_cam = angles_to_camera_vector(ax_a, ay_a, standoff_m)

    err_cam = p_target_cam - p_desired_cam
    return camera_to_body(err_cam, mount_rpy_deg)
