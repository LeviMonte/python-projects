# MIT License -- see LICENSE file.
"""Detection adapter for YOLOv8 OBB output."""

from .obb import OBBDetection, from_ultralytics_obb, best_target

__all__ = ["OBBDetection", "from_ultralytics_obb", "best_target"]
