# ecovision-targeting

Aim-assist for the EcoVision spray drone: consumes YOLOv8 **OBB** detections
of Spotted Lanternfly egg masses from the forward-facing Pi AI Camera,
commands small GUIDED-mode MAVLink corrections that put the target on the
calibrated spray impact point at the calibrated standoff distance, and fires
the diaphragm pump. MIT licensed.

**Bench mode is the default.** `ecovision-target` logs every intended MAVLink
command and dry-fires the pump until you explicitly pass `--live` (and type
`LIVE` at the confirmation prompt). This software never arms, never takes
off, never changes flight mode — the operator does that. It only sends small
velocity nudges and pump triggers, and it stands down the moment the FC
leaves GUIDED (failsafe RTL/LAND always wins).

## Coordinate frames

```
        CAMERA frame (OpenCV)                 BODY frame (ArduCopter FRD)
                                                                
             +Z (optical axis,                      +X (forward, nose)
              out of the lens,                       ^
              toward the tree)                       |
               ^                                     |
               |                              +Y <---+   (right)
      +--------|--------+                     (down = +Z, into the ground)
      |        |        |
      |        o------> +X (image right)     Forward-facing camera mapping:
      |        |        |                       cam +Z -> body +X
      |        v        |                       cam +X -> body +Y
      +--------+--------+                       cam +Y -> body +Z
              +Y (image down)

      NOZZLE = camera optical center + lever arm (x,y,z measured in the
      CAMERA frame during calibration step 2). The "spray hits here"
      impact map (step 3) captures the full camera->nozzle->spray-arc
      geometry empirically, per standoff distance, in PIXEL space —
      so the runtime aims the *spray*, not the lens.
```

The aim pipeline per frame:

1. detection pixel `(cx, cy)` → undistort → bearing/elevation angles
   (`atan2((u-cx0), fx)`, `atan2((v-cy0), fy)`)
2. depth `Z`: MAVLink rangefinder if present, else monocular size:
   `Z = size_scale * (target_size_m * f) / pixel_long_side` (rough — carries
   an explicit ±error band; the target-size assumption is config)
3. angles + Z → 3D point in camera frame (`X = Z·tan(ax)`, `Y = Z·tan(ay)`)
4. camera → body (FRD) via the nominal remap + calibrated mount misalignment
5. error = target − (calibrated aim point pushed to standoff distance);
   P-controller → clamped body-frame velocity setpoint
   (`SET_POSITION_TARGET_LOCAL_NED`, `MAV_FRAME_BODY_OFFSET_NED`)
6. inside aim tolerance + standoff tolerance + conf ≥ 0.80 for N consecutive
   frames → fire pump (via the project's existing `pump_control.py`) → cooldown

State machine: `SEARCH → ACQUIRE → ALIGN → STABLE → SPRAY → COOLDOWN → SEARCH`.

## Install (Pi 5, Bookworm, PEP 668)

```bash
source ~/yolo-env/bin/activate          # the project venv
pip install -e ".[pi,dev]"              # pymavlink, opencv-headless, gpiozero
sudo apt install python3-picamera2      # camera stack comes from apt
```

`pump_control.py` must be importable (it lives in the project root — either
run from there or add it to `PYTHONPATH`). Live pump firing refuses to start
without it; its 5-second hard ceiling and signal-handler cleanup remain the
last line of defense and are never bypassed.

## Calibration first — the runtime refuses to start without it

```bash
ecovision-calibrate all            # guided, in order, first time
ecovision-calibrate status         # what's done / what's missing
ecovision-calibrate impact         # re-run any single step later
```

| # | step        | what it measures | gate |
|---|-------------|------------------|------|
| 1 | `intrinsics`| fx, fy, principal point, distortion (chessboard, live coverage feedback, rejects reprojection error ≥ 1 px) | required |
| 2 | `offset`    | camera→nozzle lever arm + camera mount misalignment | required |
| 3 | `impact`    | **"spray hits here"**: per-distance (30/60/90 cm) impact pixel + dispersion radius, from dyed-water shots at paper, auto-blob-detected or clicked | required |
| 4 | `depth`     | fits `size_scale` for monocular depth from a known-size target at measured distances | required |
| 5 | `latency`   | detection-frame → water-on-target delay | recommended |
| 6 | `validate`  | end-to-end dry run: zero-error at aim point, direction sanity checks, pass/fail | recommended |

Results go to `calibration.yaml` — versioned (`schema_version`), timestamped,
stamped with software version + git rev, written atomically, and never
overwritten without confirmation. Each step is independently re-runnable;
partial calibrations resume where they left off. The runtime re-validates the
file on every start and refuses if it is missing, incomplete, malformed, or
older than `max_calibration_age_days` (default 90 — geometry drifts with
rebuilds).

All steps accept file input (`--dir`, `--image-pairs`, `--no-camera`,
`--manual`) so they can be developed and rehearsed off the drone.

## Running

```bash
ecovision-target                   # BENCH: logs commands, dry-fires pump
ecovision-target --live            # real corrections + real pump (confirm)
```

Config lives in `config.yaml` (all keys optional; defaults in
`ecovision_targeting/config/loader.py` — no magic numbers in code):

```yaml
mavlink_connection: /dev/serial0    # Pi UART to Pixhawk; SiK/UDP also fine
mavlink_baud: 57600
standoff_m: 0.30
target_size_m: 0.025                # assumed egg-mass long axis
aim_tolerance_px: 25
stable_frames_required: 5
max_velocity_ms: 0.25               # hard clamps
max_step_m: 0.20
max_total_displacement_m: 2.0
pump_gpio_pin: 17
spray_cooldown_s: 5
max_sprays_per_session: 20
```

Structured logs (JSONL + CSV) land in `logs/`: every detection, depth
estimate, computed offset, velocity command, state transition, and fire —
logged **before** it is acted on, so a bench-mode log is a complete preview
of what live mode would do.

## Safety model

- **Never** arms, takes off, or changes flight mode.
- Stops commanding instantly when: heartbeat stale, FC not in GUIDED
  (failsafe took over — never fought), target lost, loop stalled, or the
  cumulative commanded displacement since ACQUIRE exceeds its budget.
- Never fires when: depth estimate missing or outside the calibrated impact
  range, cooldown active, session spray cap reached, or duration outside
  `(0, 5]` s. The relay itself is only ever driven by `pump_control.py`,
  which forces the pin LOW on any signal/exit.
- Velocity setpoints are only valid ~3 s on ArduCopter — if this process
  dies, the drone stops moving on its own.

## Tests

```bash
pytest            # geometry/depth/aim math with hand-computed values,
                  # state machine walk-throughs, failsafe behavior
```

## Decisions adopted (defaults, per project assumptions)

pymavlink over DroneKit; velocity setpoints in `MAV_FRAME_BODY_OFFSET_NED`;
standoff 30 cm; egg-mass size 2.5 cm; monocular size-depth with automatic
rangefinder preference when the FC exposes `DISTANCE_SENSOR`/`RANGEFINDER`;
CLI-only wizard (web UI deferred); connection string config-driven
(`/dev/serial0` default, SiK/UDP strings accepted). Depth is the weakest
link by design — the ±30% size band is surfaced on every estimate, and the
impact-map interpolation refuses to extrapolate beyond calibrated distances.
