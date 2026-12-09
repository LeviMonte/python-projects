#!/usr/bin/env python3
"""
autospray_imx500.py -- detect-and-spray running ON THE AI CAMERA.

Same job as autospray.py, completely different front-end. The IMX500 runs the
network on the sensor and delivers results as tensors in the frame METADATA --
nothing goes through model.predict(), and the Pi CPU stays nearly free.

The spray interlocks are NOT reimplemented here. They come from
spray_interlock.py, shared with autospray.py and covered by
test_autospray_logic.py. One place to get pump safety right.

    camera (IMX500 runs YOLO on-sensor)
        -> metadata tensors
        -> boxes/scores/classes
        -> SprayGate (confirm / cooldown / re-arm / ceiling)
        -> pump_control.spray()

⚠️ UNVERIFIED AGAINST HARDWARE. This was written from the picamera2 IMX500
   API and the Ultralytics IMX export docs, not against a running camera.
   The one thing most likely to need adjusting is how the output tensors are
   laid out for an Ultralytics-exported model. RUN --dump-tensors FIRST: it
   prints the shapes and does nothing else. If they don't match what the
   parser expects, send me the output and it's a small fix.

USAGE
    # 1. what do the tensors actually look like?
    python3 autospray_imx500.py --dump-tensors

    # 2. dry run
    python3 autospray_imx500.py --save-frames

    # 3. live
    python3 autospray_imx500.py --live --save-frames
"""

from __future__ import annotations

import argparse
import atexit
import signal
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from spray_interlock import Pump, SprayGate, log  # noqa: E402

MODEL_RPK = Path.home() / "ecovision" / "models" / "ecovision_4class_v1.rpk"
LABELS = Path.home() / "ecovision" / "models" / "labels.txt"

CLASS_NAMES = [
    "Lantern-Fly-Eggs",
    "Adult Spotted Lanternfly",
    "Early Nymph Spotted Lanternfly",
    "Late Nymph Spotted Lanternfly",
]

CONF_THRESHOLD = 0.40
SPRAY_SECONDS = 0.6
COOLDOWN_SECONDS = 8.0
CONFIRM_FRAMES = 3
CLEAR_FRAMES = 3
MAX_SPRAYS = 40
STARTUP_GRACE = 5.0
IOU = 0.65
MAX_DETECTIONS = 10

EVENT_DIR = Path.home() / "ecovision" / "spray_events"


# --------------------------------------------------------------------------

def parse_detections(imx500, intrinsics, metadata, threshold, target_class):
    """Metadata tensors -> [(cx, cy, conf, cls), ...] in NORMALIZED coords.

    Normalized rather than pixels because the interlocks only care about
    whether something is there, not where. convert_inference_coords() is used
    only for the annotated JPEGs.
    """
    np_outputs = imx500.get_outputs(metadata, add_batch=True)
    if np_outputs is None:
        # No fresh network result on this camera frame. Returning None (not [])
        # matters: [] would tell the SprayGate "target gone" and reset its
        # confirmation count every time a frame arrives without a result.
        return None

    input_w, input_h = imx500.get_input_size()

    try:
        if getattr(intrinsics, "postprocess", None) == "nanodet":
            from picamera2.devices.imx500.postprocess import (
                postprocess_nanodet_detection, scale_boxes)
            boxes, scores, classes = postprocess_nanodet_detection(
                outputs=np_outputs[0], conf=threshold,
                iou_thres=IOU, max_out_dets=MAX_DETECTIONS)[0]
            boxes = scale_boxes(boxes, 1, 1, input_h, input_w, False, False)
        else:
            # Ultralytics IMX export (verified from model_imx.onnx, 8.4.174):
            #   [0] boxes (N,4) xyxy in input pixels  [1] scores (N,)
            #   [2] classes (N,)                       [3] n_valid
            boxes = np_outputs[0][0]
            scores = np_outputs[1][0]
            classes = np_outputs[2][0]
            if len(np_outputs) > 3:
                n_valid = int(np_outputs[3].reshape(-1)[0])
                boxes, scores, classes = boxes[:n_valid], scores[:n_valid], classes[:n_valid]
            if getattr(intrinsics, "bbox_normalization", False):
                boxes = boxes / input_h
            if getattr(intrinsics, "bbox_order", None) == "xy":
                boxes = boxes[:, [1, 0, 3, 2]]
    except Exception as e:
        log(f"!! tensor parse failed: {e}  (run --dump-tensors and send me the shapes)")
        return []

    out = []
    for box, score, cls in zip(boxes, scores, classes):
        if float(score) < threshold:
            continue
        c = int(cls)
        if target_class is not None and c != target_class:
            continue
        y0, x0, y1, x1 = (float(v) for v in box[:4])
        out.append(((x0 + x1) / 2, (y0 + y1) / 2, float(score), c, box))
    return out


def dump_tensors(imx500, picam2, n=5):
    log("capturing a few frames and printing raw output tensor shapes...")
    log("(point the camera at something, ideally a lanternfly photo)")
    got, waited, deadline = 0, 0, time.monotonic() + 120
    i = -1
    while got < n and time.monotonic() < deadline:
        i += 1
        md = picam2.capture_metadata()
        outs = imx500.get_outputs(md, add_batch=True)
        if outs is None:
            waited += 1
            if waited % 10 == 1:
                log(f"  frame {i}: no output tensors yet (network still starting)")
            time.sleep(0.5)
            continue
        got += 1
        try:
            dnn_ms, dsp_ms = imx500.get_kpi_info(md)
            log(f"  kpi: dnn {dnn_ms:.1f} ms  dsp {dsp_ms:.1f} ms")
        except Exception:
            pass
        log(f"  frame {i}: {len(outs)} tensors")
        for j, t in enumerate(outs):
            try:
                log(f"     [{j}] shape={t.shape} dtype={t.dtype} "
                    f"min={t.min():.4f} max={t.max():.4f}")
            except Exception:
                log(f"     [{j}] {type(t)}")
        time.sleep(0.5)
    log(f"input size: {imx500.get_input_size()}")
    ni = imx500.network_intrinsics
    for attr in ("task", "postprocess", "bbox_normalization", "bbox_order", "labels"):
        v = getattr(ni, attr, "<absent>")
        if attr == "labels" and isinstance(v, list):
            v = f"{len(v)} labels: {v[:6]}"
        log(f"  intrinsics.{attr} = {v}")
    log("")
    log("Expected for the Ultralytics IMX export: 4 tensors --")
    log("  [0] boxes (N,4) xyxy pixels, max<=640   [1] scores (N,) max<1.0")
    log("  [2] classes (N,) in 0..3                [3] n_valid (1,)")
    log("A score of exactly 1.000 means the decode is wrong -- stop.")
    log("If it looks different, send me this output.")


# --------------------------------------------------------------------------

def run(args) -> int:
    rpk = Path(args.model).expanduser()
    if not rpk.exists():
        log(f"!! model not found: {rpk}")
        log("   Build it with deploy_imx500.sh -- this needs the .rpk, not a .pt.")
        return 1

    try:
        from picamera2 import Picamera2
        from picamera2.devices import IMX500
        from picamera2.devices.imx500 import NetworkIntrinsics
    except ImportError as e:
        log(f"!! picamera2 IMX500 support not available: {e}")
        log("   sudo apt install imx500-all imx500-tools && sudo reboot")
        return 1

    # IMX500 must be constructed BEFORE Picamera2 -- it uploads the network
    # firmware to the sensor, which takes a while on the first run.
    log(f"loading network onto the sensor: {rpk.name}")
    log("   (first load takes ~1-2 minutes -- the firmware is going to the camera)")
    imx500 = IMX500(str(rpk))

    intrinsics = imx500.network_intrinsics
    if not intrinsics:
        intrinsics = NetworkIntrinsics()
        intrinsics.task = "object detection"
    # An .rpk built by imx500-package from an Ultralytics packerOut.zip carries
    # no box-format intrinsics. The export emits xyxy boxes in input pixels, so
    # normalise them and swap to the (y0,x0,y1,x1) order that this parser and
    # convert_inference_coords() expect -- same settings as Ultralytics' own
    # Raspberry Pi AI Camera example (--bbox-normalization --bbox-order xy).
    if not getattr(intrinsics, "bbox_normalization", False):
        intrinsics.bbox_normalization = True
    if getattr(intrinsics, "bbox_order", None) != "xy":
        intrinsics.bbox_order = "xy"
    if getattr(intrinsics, "labels", None) is None:
        labels_path = Path(args.labels).expanduser()
        if labels_path.exists():
            intrinsics.labels = labels_path.read_text().splitlines()
        else:
            intrinsics.labels = CLASS_NAMES
    try:
        intrinsics.update_with_defaults()
    except Exception:
        pass

    names = {i: n for i, n in enumerate(intrinsics.labels or CLASS_NAMES)}

    picam2 = Picamera2(imx500.camera_num)
    config = picam2.create_preview_configuration(
        controls={"FrameRate": args.fps}, buffer_count=8)
    try:
        imx500.show_network_fw_progress_bar()
    except Exception:
        pass
    picam2.start(config, show_preview=False)
    time.sleep(1.0)

    if args.dump_tensors:
        dump_tensors(imx500, picam2)
        picam2.stop()
        return 0

    log("   classes: " + ", ".join(f"{i}={n}" for i, n in sorted(names.items())))
    log("   firing on ANY class (spray whatever you find)"
        if args.target_class is None
        else f"   FIRING ONLY ON class {args.target_class} "
             f"({names.get(args.target_class, '?')})")

    pump = Pump(live=args.live, spray_seconds=args.spray)
    atexit.register(pump.off)

    stop = {"now": False}

    def handle_signal(signum, _f):
        log(f"signal {signum} -- shutting down")
        stop["now"] = True

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    session_dir = None
    if args.save_frames:
        session_dir = Path(args.event_dir).expanduser() / \
            f"imx_session_{datetime.now():%Y%m%d_%H%M%S}"
        session_dir.mkdir(parents=True, exist_ok=True)
        log(f"saving spray-event frames -> {session_dir}")

    started = time.monotonic()
    gate = SprayGate(confirm=args.confirm, clear_frames=args.clear_frames,
                     cooldown=args.cooldown, max_sprays=args.max_sprays,
                     startup_grace=args.startup_grace,
                     require_clear=args.require_clear, started=started)
    sprays = frames = nn_results = 0
    stat_mark, stat_frames, stat_nn = time.monotonic(), 0, 0

    log("=" * 66)
    log(f"SCANNING ON-SENSOR  conf>={args.conf}  spray={pump.spray_seconds}s  "
        f"cooldown={args.cooldown}s  confirm={args.confirm}")
    log("=" * 66)

    try:
        while not stop["now"]:
            request = picam2.capture_request()
            try:
                metadata = request.get_metadata()
                hits = parse_detections(imx500, intrinsics, metadata,
                                        args.conf, args.target_class)
                frames += 1
                stat_frames += 1
                now = time.monotonic()
                if hits is not None:
                    nn_results += 1
                    stat_nn += 1

                if now - stat_mark >= 10.0:
                    kpi = ""
                    try:  # sensor-reported timing: network runtime on the IMX500
                        dnn_ms, dsp_ms = imx500.get_kpi_info(metadata)
                        kpi = f" | dnn {dnn_ms:.1f} ms  dsp {dsp_ms:.1f} ms"
                    except Exception:
                        pass
                    dt = now - stat_mark
                    log(f"   ...camera {stat_frames / dt:.1f} fps | "
                        f"on-sensor inference {stat_nn / dt:.1f} results/s{kpi} | "
                        f"{frames} frames | {sprays} sprays")
                    stat_mark, stat_frames, stat_nn = now, 0, 0

                if hits is None:
                    continue          # no new inference on this frame -- don't touch the gate
                if gate.update(bool(hits), now) != "fire":
                    continue

                cx, cy, conf, cls, raw_box = max(hits, key=lambda d: d[2])
                sprays += 1
                log(f">>> TARGET {names.get(cls, cls)} conf={conf:.2f} "
                    f"at ({cx:.2f},{cy:.2f}) -- SPRAY #{sprays}")

                if session_dir is not None:
                    try:
                        import cv2
                        frame = request.make_array("main")
                        # main stream is XBGR8888 = RGBX bytes; OpenCV wants BGR
                        frame = cv2.cvtColor(frame, cv2.COLOR_RGBA2BGR)
                        x, y, w, h = imx500.convert_inference_coords(
                            raw_box, metadata, picam2)
                        cv2.rectangle(frame, (int(x), int(y)),
                                      (int(x + w), int(y + h)), (0, 255, 0), 2)
                        cv2.putText(frame, f"{names.get(cls, cls)} {conf:.2f}",
                                    (int(x), max(0, int(y) - 6)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                        cv2.imwrite(str(session_dir /
                            f"spray{sprays:03d}_{datetime.now():%H%M%S}"
                            f"_conf{conf:.2f}.jpg"), frame)
                    except Exception as e:
                        log(f"   (couldn't save frame: {e})")

                pump.fire()
                gate.note_fired(time.monotonic())
                log(f"    cooldown {args.cooldown}s"
                    + (" + waiting for frame to clear" if args.require_clear else ""))
            finally:
                request.release()

    except Exception as e:
        log(f"!! ERROR: {e}")
        raise
    finally:
        pump.off()
        try:
            picam2.stop()
        except Exception:
            pass
        elapsed = time.monotonic() - started
        log("=" * 66)
        log(f"STOPPED after {elapsed:.0f}s -- {frames} frames "
            f"({frames / max(elapsed, 1):.1f} fps), {sprays} sprays")
        log("pump relay forced OFF")
    return 0


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="EcoVision detect-and-spray, inference on the IMX500 sensor.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--live", action="store_true",
                   help="actually energize the relay (default: dry run)")
    p.add_argument("--model", default=str(MODEL_RPK), help="path to the .rpk")
    p.add_argument("--labels", default=str(LABELS))
    p.add_argument("--conf", type=float, default=CONF_THRESHOLD)
    p.add_argument("--target-class", type=int, default=None)
    p.add_argument("--fps", type=int, default=15,
                   help="camera frame rate; 15 is the max at which the IMX500 returns a result on EVERY frame for this 640px model (measured 2026-10-07)")

    p.add_argument("--spray", type=float, default=SPRAY_SECONDS)
    p.add_argument("--cooldown", type=float, default=COOLDOWN_SECONDS)
    p.add_argument("--confirm", type=int, default=CONFIRM_FRAMES)
    p.add_argument("--clear-frames", type=int, default=CLEAR_FRAMES)
    p.add_argument("--no-require-clear", dest="require_clear", action="store_false")
    p.add_argument("--max-sprays", type=int, default=MAX_SPRAYS)
    p.add_argument("--startup-grace", type=float, default=STARTUP_GRACE)

    p.add_argument("--save-frames", action="store_true")
    p.add_argument("--event-dir", default=str(EVENT_DIR))
    p.add_argument("--dump-tensors", action="store_true",
                   help="print raw output tensor shapes and exit -- RUN THIS FIRST")

    p.set_defaults(require_clear=True)
    return p.parse_args(argv)


if __name__ == "__main__":
    sys.exit(run(parse_args()))
