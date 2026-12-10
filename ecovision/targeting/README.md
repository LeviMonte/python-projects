# ecovision-targeting

Aim-assist for the EcoVision drone: takes YOLOv8 detections from the Pi camera, nudges the drone in GUIDED mode so the target lines up with the spray point, then fires the pump.

Bench mode by default. Pass `--live` to actually command the drone.

    pip install -e .
    pytest
    ecovision-target --help
