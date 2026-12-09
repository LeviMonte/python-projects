# MIT License -- see LICENSE file.
"""Camera capture for the Pi AI Camera (IMX500) via picamera2/libcamera.

On the Pi: picamera2 comes from apt (python3-picamera2). Off the Pi (dev
machine, CI), open_camera() raises CameraUnavailable and callers fall back
to file-based frames -- every calibration step accepts --image/--dir input
for exactly this reason.
"""

from __future__ import annotations


class CameraUnavailable(Exception):
    pass


class PiCamera:
    """Thin wrapper: RGB numpy frames from picamera2."""

    def __init__(self, width: int, height: int):
        try:
            from picamera2 import Picamera2  # apt: python3-picamera2
        except ImportError as e:
            raise CameraUnavailable(
                "picamera2 not available -- on the Pi install with "
                "'sudo apt install python3-picamera2'; off the Pi use "
                "file input (--image/--dir).") from e
        self.cam = Picamera2()
        config = self.cam.create_still_configuration(
            main={"size": (width, height), "format": "RGB888"})
        self.cam.configure(config)
        self.cam.start()

    def capture(self):
        """One RGB frame as an (H, W, 3) uint8 numpy array."""
        return self.cam.capture_array("main")

    def close(self):
        self.cam.stop()
        self.cam.close()


def open_camera(width: int, height: int) -> PiCamera:
    return PiCamera(width, height)
