from __future__ import annotations


class CameraUnavailable(Exception):
    pass


class PiCamera:

    def __init__(self, width: int, height: int):
        try:
            from picamera2 import Picamera2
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
        return self.cam.capture_array("main")

    def close(self):
        self.cam.stop()
        self.cam.close()


def open_camera(width: int, height: int) -> PiCamera:
    return PiCamera(width, height)
