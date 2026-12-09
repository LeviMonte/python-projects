# MIT License -- see LICENSE file.
"""EcoVision targeting: aim-assist for a spray drone.

Camera detects a Spotted Lanternfly egg mass (YOLOv8 OBB); this package
translates the detection into GUIDED-mode MAVLink corrections that center
the target on the calibrated spray impact point at the calibrated standoff
distance, then fires the pump.

Entry points: ``ecovision-calibrate`` and ``ecovision-target`` (see cli.py).
"""

__version__ = "0.1.0"
