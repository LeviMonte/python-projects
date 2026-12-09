# MIT License -- see LICENSE file.
"""Geometry: pixel -> angle -> 3D -> body/nozzle frame transforms + depth.

Coordinate frames (see README for the diagram):

* CAMERA frame (OpenCV convention): +X right in image, +Y down in image,
  +Z forward along the optical axis (out of the lens, toward the tree).
* BODY frame (ArduCopter FRD): +X forward (nose), +Y right, +Z down.
* NOZZLE point: the nozzle tip, expressed as a fixed offset from the camera
  optical center, measured in the CAMERA frame during calibration.

For the forward-facing camera the nominal camera->body rotation maps
cam Z -> body X, cam X -> body Y, cam Y -> body Z. Mount misalignment
(roll/pitch/yaw from calibration) is applied on top.
"""

from .transforms import (
    pixel_to_angles,
    angles_to_camera_vector,
    camera_to_body,
    body_error_from_pixel,
    rpy_deg_to_matrix,
    CAM_TO_BODY_NOMINAL,
    undistort_pixel,
)
from .depth import estimate_depth_from_size, DepthEstimate

__all__ = [
    "pixel_to_angles",
    "angles_to_camera_vector",
    "camera_to_body",
    "body_error_from_pixel",
    "rpy_deg_to_matrix",
    "CAM_TO_BODY_NOMINAL",
    "undistort_pixel",
    "estimate_depth_from_size",
    "DepthEstimate",
]
