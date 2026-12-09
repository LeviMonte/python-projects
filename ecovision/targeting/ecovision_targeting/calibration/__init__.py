# MIT License -- see LICENSE file.
"""The calibration wizard: first-class, guided, resumable.

Steps (run in order the first time; each is independently re-runnable):

  1. intrinsics -- fx, fy, principal point, distortion (OpenCV chessboard)
  2. offset     -- camera->nozzle lever arm + camera mount orientation
  3. impact     -- "spray hits here": per-distance impact pixel + dispersion
  4. depth      -- fit the monocular size->distance model
  5. latency    -- detection frame -> water-on-target delay
  6. validate   -- end-to-end dry run, pass/fail

The targeting runtime refuses to start until steps 1-4 exist and validate.
"""

from .store import CalibrationStore

__all__ = ["CalibrationStore"]
