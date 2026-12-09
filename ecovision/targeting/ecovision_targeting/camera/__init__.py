# MIT License -- see LICENSE file.
"""Camera capture (picamera2/libcamera) with a file-based fallback."""

from .capture import open_camera, CameraUnavailable

__all__ = ["open_camera", "CameraUnavailable"]
