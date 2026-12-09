# MIT License -- see LICENSE file.
"""CLI entry points: ecovision-calibrate and ecovision-target.

ecovision-target is BENCH MODE BY DEFAULT: it logs every intended MAVLink
command and dry-fires the pump. `--live` is the single opt-in flag that
sends real commands and really fires -- and it still never arms, takes off,
or changes flight mode. The operator arms and positions the drone.
"""

from __future__ import annotations

import argparse
import sys
import time

from .config import (AppConfig, CalibrationError, load_calibration)
from .logging_utils import MissionLog


# ==========================================================================
# ecovision-calibrate
# ==========================================================================

def calibrate_main(argv=None) -> int:
    from .calibration.store import CalibrationStore
    from .calibration import steps as S

    p = argparse.ArgumentParser(
        prog="ecovision-calibrate",
        description="Guided calibration wizard. Run 'all' the first time; "
                    "any step is independently re-runnable later.")
    p.add_argument("--calibration-file", default="calibration.yaml")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--yes", action="store_true",
                   help="assume yes on overwrite prompts (scripted runs)")
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--height", type=int, default=1080)
    sub = p.add_subparsers(dest="step", required=True)

    sub.add_parser("status", help="show which steps are done / missing")

    sp = sub.add_parser("intrinsics", help="step 1: camera intrinsics")
    sp.add_argument("--board", default="9x6", help="inner corners COLSxROWS")
    sp.add_argument("--square-size-m", type=float, default=0.024)
    sp.add_argument("--frames", type=int, default=15)
    sp.add_argument("--dir", help="use saved images instead of live capture")
    sp.add_argument("--max-reprojection-error", type=float, default=1.0)

    sub.add_parser("offset", help="step 2: camera->nozzle lever arm")

    sp = sub.add_parser("impact", help="step 3: spray impact-point mapping")
    sp.add_argument("--distances", type=float, nargs="+",
                    default=[0.30, 0.60, 0.90])
    sp.add_argument("--fire-duration", type=float, default=0.5)
    sp.add_argument("--no-fire", action="store_true",
                    help="you fire the pump manually instead")
    sp.add_argument("--image-pairs",
                    help="offline: comma list before1,after1,before2,after2,...")

    sp = sub.add_parser("depth", help="step 4: monocular depth fit")
    sp.add_argument("--distances", type=float, nargs="+",
                    default=[0.30, 0.60, 0.90])
    sp.add_argument("--target-size-m", type=float, default=0.025)
    sp.add_argument("--no-camera", action="store_true",
                    help="type pixel lengths instead of capturing")

    sp = sub.add_parser("latency", help="step 5: detection->impact delay")
    sp.add_argument("--fire-duration", type=float, default=0.5)
    sp.add_argument("--manual", action="store_true",
                    help="enter a hand-measured value")

    sub.add_parser("validate", help="step 6: end-to-end dry validation")

    sub.add_parser("all", help="run steps 1-6 in order")

    args = p.parse_args(argv)
    store = CalibrationStore(args.calibration_file, assume_yes=args.yes)

    if args.step == "status":
        print(f"calibration file: {store.path}")
        for name, st in store.status().items():
            print(f"  {name:14s} {st}")
        errs = store.validation_errors()
        if errs:
            print("\nnot yet runnable -- remaining problems:")
            for e in errs:
                print(f"  - {e}")
        else:
            print("\ncalibration VALID -- targeting runtime will accept it.")
        return 0

    step_funcs = {
        "intrinsics": S.step_intrinsics,
        "offset": S.step_offset,
        "impact": S.step_impact,
        "depth": S.step_depth,
        "latency": S.step_latency,
        "validate": S.step_validate,
    }

    if args.step == "all":
        # 'all' needs the union of step defaults; re-invoke per step so each
        # gets its own defaults. Interactive prompts pause between steps.
        for name in ("intrinsics", "offset", "impact", "depth", "latency",
                     "validate"):
            print(f"\n########## {name} ##########")
            rc = calibrate_main(
                ["--calibration-file", args.calibration_file,
                 "--config", args.config]
                + (["--yes"] if args.yes else []) + [name])
            if rc != 0:
                return rc
        return 0

    step_funcs[args.step](store, args)
    return 0


# ==========================================================================
# ecovision-target
# ==========================================================================

def target_main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="ecovision-target",
        description="Aim-assist targeting loop. BENCH (props-off, dry-fire, "
                    "log-only) by default.")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--live", action="store_true",
                   help="send REAL MAVLink corrections and REALLY fire the "
                        "pump. Everything else stays bench-safe.")
    p.add_argument("--max-runtime-s", type=float, default=0,
                   help="stop after this many seconds (0 = until Ctrl-C)")
    args = p.parse_args(argv)
    bench = not args.live

    cfg = AppConfig.from_file(args.config)

    # ---- calibration gate: refuse to run without valid calibration ----
    try:
        cal = load_calibration(cfg.calibration_file,
                               max_age_days=cfg.max_calibration_age_days)
    except CalibrationError as e:
        print(f"REFUSING TO START: {e}", file=sys.stderr)
        print("Run 'ecovision-calibrate status' to see what's missing.",
              file=sys.stderr)
        return 2

    log = MissionLog(cfg.log_dir, echo=True)
    log.event("startup", bench=bench, calibration_created=cal.created,
              standoff_m=cfg.standoff_m)

    if not bench:
        print("*** LIVE MODE: real MAVLink velocity commands + real pump. ***")
        print("*** This tool never arms or takes off -- operator does.    ***")
        if input("type LIVE to confirm: ").strip() != "LIVE":
            print("aborted.")
            return 1

    from .control.mavlink_io import make_link
    from .spray.pump import PumpController
    from .statemachine import TargetingStateMachine

    link = make_link(bench, cfg.mavlink_connection, cfg.mavlink_baud, log=log)
    link.connect()
    pump = PumpController(cfg.spray_duration_s, cfg.spray_cooldown_s,
                          cfg.max_sprays_per_session, dry_fire=bench, log=log)
    sm = TargetingStateMachine(cfg, cal, link, pump, log=log)

    detector = _make_detector(cfg, log, bench)

    period = 1.0 / cfg.control_rate_hz
    t_end = time.monotonic() + args.max_runtime_s if args.max_runtime_s else None
    print(f"targeting loop up ({'BENCH' if bench else 'LIVE'}), "
          f"{cfg.control_rate_hz} Hz. Ctrl-C to stop.")
    try:
        while t_end is None or time.monotonic() < t_end:
            t0 = time.monotonic()
            det = detector()
            sm.step(det)
            dt = time.monotonic() - t0
            if dt > 2 * period:
                # loop stalled (slow inference?) -- hold, don't accumulate lag
                log.event("loop_stall", dt=dt)
                link.send_hold()
            time.sleep(max(0.0, period - dt))
    except KeyboardInterrupt:
        print("\nstopping.")
    finally:
        try:
            link.send_hold()
        except Exception:
            pass
        pump.shutdown()
        link.close()
        log.event("shutdown", sprays_fired=pump.sprays_fired)
        log.close()
        print(f"logs: {log.jsonl_path}")
    return 0


def _make_detector(cfg: AppConfig, log, bench: bool):
    """Returns a zero-arg callable producing the best OBBDetection or None.

    Live path: Pi camera + ultralytics YOLOv8-OBB (the project's
    adults_obb_v1.pt until the Phase 2 two-class model lands). If camera or
    ultralytics are unavailable and we're in bench mode, fall back to a
    no-detection stub so the loop and logging can still be exercised.
    """
    from .detection import from_ultralytics_obb, best_target
    try:
        from ultralytics import YOLO
        from .camera import open_camera
        import os
        model_path = os.environ.get(
            "ECOVISION_MODEL", os.path.expanduser(
                "~/ecovision/models/adults_obb_v1.pt"))
        model = YOLO(model_path)
        cam = open_camera(cfg.image_width, cfg.image_height)
        log.event("detector", model=model_path)

        def detect():
            ts = time.monotonic()
            frame = cam.capture()
            results = model.predict(frame, verbose=False)
            dets = from_ultralytics_obb(results[0], timestamp=ts)
            return best_target(dets, cfg.target_class_id,
                               cfg.confidence_threshold)
        return detect
    except Exception as e:
        if not bench:
            raise
        log.event("detector", fallback="none-stub", reason=str(e))
        print(f"note: no camera/model available ({e}); bench loop runs "
              "with no detections.")
        return lambda: None


if __name__ == "__main__":
    sys.exit(target_main())
