#!/usr/bin/env python3
from __future__ import annotations

import argparse
import atexit
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from spray_interlock import Pump, SprayGate, log, ABSOLUTE_MAX_SPRAY_S  # noqa: E402


MODEL_PATH = Path.home() / "ecovision" / "models" / "ecovision_4class_v1.pt"
NCNN_PATH = Path.home() / "ecovision" / "models" / "ecovision_4class_v1_ncnn_model"

CONF_THRESHOLD = 0.40
CONFIRM_DEFAULT_NOTE = "raise --confirm if 0.40 proves twitchy"
TARGET_CLASS = None

SPRAY_SECONDS = 0.6
COOLDOWN_SECONDS = 8.0
CONFIRM_FRAMES = 3
CLEAR_FRAMES = 3
MAX_SPRAYS = 40
STARTUP_GRACE = 5.0

FRAME_W, FRAME_H = 640, 480
IMGSZ = 416
SHUTTER_US = 4000

EVENT_DIR = Path.home() / "ecovision" / "spray_events"


class FrameGrabber(threading.Thread):

    def __init__(self, cam):
        super().__init__(daemon=True)
        self.cam = cam
        self._lock = threading.Lock()
        self._frame = None
        self._stamp = 0.0
        self._count = 0
        self._stop = threading.Event()

    def run(self):
        while not self._stop.is_set():
            try:
                f = self.cam.capture_array("main")
            except Exception as e:
                log(f"!! capture error: {e}")
                time.sleep(0.1)
                continue
            with self._lock:
                self._frame = f
                self._stamp = time.monotonic()
                self._count += 1

    def latest(self):
        with self._lock:
            if self._frame is None:
                return None, 0.0
            return self._frame, time.monotonic() - self._stamp

    @property
    def captured(self) -> int:
        with self._lock:
            return self._count

    def stop(self):
        self._stop.set()


_SUSPICIOUS_CONF_WARNED = False


def warn_if_suspicious(dets) -> None:
    global _SUSPICIOUS_CONF_WARNED
    if _SUSPICIOUS_CONF_WARNED or not any(d[2] >= 0.999 for d in dets):
        return
    _SUSPICIOUS_CONF_WARNED = True
    log("!! conf=1.000 seen -- real detections essentially never do that.")
    log("   This usually means the output is being decoded with the wrong")
    log("   geometry. Most likely cause: an NCNN export run at an imgsz it")
    log("   was not built for. Check the imgsz line above and look at the")
    log("   saved frame before trusting anything this run fired on.")


def ready_selftest(grabber, model, pump, args, timeout: float = 15.0) -> bool:
    log("-" * 66)
    log("STARTUP SELF-TEST")

    deadline = time.monotonic() + timeout
    frame = None
    while time.monotonic() < deadline:
        frame, _age = grabber.latest()
        if frame is not None:
            break
        time.sleep(0.1)
    if frame is None:
        log(f"!! FAIL: no camera frame in {timeout:.0f}s.")
        log("   Usually another process owns the CSI camera. Check:")
        log("     systemctl is-active ecovision-record")
        return False
    shape = getattr(frame, "shape", None)
    dims = f"{shape[1]}x{shape[0]}" if shape is not None and len(shape) >= 2 else "?"
    log(f"   camera OK   frame {dims}")

    try:
        t0 = time.perf_counter()
        result = model.predict(frame, imgsz=args.imgsz, verbose=False)[0]
        infer_ms = (time.perf_counter() - t0) * 1000.0
    except Exception as e:
        log(f"!! FAIL: inference raised {type(e).__name__}: {e}")
        return False
    hits = extract_detections(result, args.conf, args.target_class)
    log(f"   model OK    {infer_ms:.0f}ms, {len(hits)} detection(s) in view now")

    if args.ready_click:
        try:
            pump.click()
        except Exception as e:
            log(f"!! FAIL: relay click raised {type(e).__name__}: {e}")
            return False
        log("   relay OK    <-- that click means ARMED")

    log("SELF-TEST PASSED -- safe to walk away")
    log("-" * 66)
    return True


def extract_detections(result, conf_threshold: float, target_class):
    out = []
    obb = getattr(result, "obb", None)
    if obb is not None and len(obb) > 0:
        xywhr = obb.xywhr.cpu().numpy()
        confs, clss = obb.conf.cpu().numpy(), obb.cls.cpu().numpy()
        for i in range(len(xywhr)):
            out.append((float(xywhr[i][0]), float(xywhr[i][1]),
                        float(confs[i]), int(clss[i])))
    else:
        boxes = getattr(result, "boxes", None)
        if boxes is not None and len(boxes) > 0:
            xywh = boxes.xywh.cpu().numpy()
            confs, clss = boxes.conf.cpu().numpy(), boxes.cls.cpu().numpy()
            for i in range(len(xywh)):
                out.append((float(xywh[i][0]), float(xywh[i][1]),
                            float(confs[i]), int(clss[i])))

    warn_if_suspicious(out)

    keep = [d for d in out if d[2] >= conf_threshold]
    if target_class is not None:
        keep = [d for d in keep if d[3] == target_class]
    return keep


def ncnn_export_imgsz(model_path: Path):
    meta = model_path / "metadata.yaml"
    if not meta.is_file():
        return None
    try:
        import yaml
        data = yaml.safe_load(meta.read_text()) or {}
    except Exception:
        return None
    v = data.get("imgsz")
    if isinstance(v, (list, tuple)) and v:
        v = v[0]
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def throttle_status() -> str:
    try:
        raw = subprocess.run(["vcgencmd", "get_throttled"],
                             capture_output=True, text=True, timeout=2).stdout
        val = int(raw.strip().split("=")[1], 16)
    except Exception:
        return ""
    flags = []
    if val & 0x1:      flags.append("UNDERVOLTAGE NOW")
    if val & 0x4:      flags.append("CPU THROTTLED NOW")
    if val & 0x8:      flags.append("TEMP LIMIT NOW")
    if val & 0x10000:  flags.append("undervoltage occurred")
    if val & 0x40000:  flags.append("throttling occurred")
    if val & 0x80000:  flags.append("temp limit occurred")
    return ", ".join(flags)


def resolve_model(arg_model: str | None) -> Path:
    if arg_model is not None:
        return Path(arg_model).expanduser()

    pt = MODEL_PATH.expanduser()
    ncnn = pt.with_name(pt.stem + "_ncnn_model")
    if ncnn.is_dir():
        return ncnn
    return pt


def run(args) -> int:
    model_path = resolve_model(args.model)
    if not model_path.exists():
        log(f"!! model not found: {model_path}")
        return 1

    backend = "NCNN" if model_path.name.endswith("_ncnn_model") else "PyTorch"
    log(f"loading model [{backend}] (first load is slow on the Pi)...")
    from ultralytics import YOLO
    model = YOLO(str(model_path), task=args.task)
    class_names = dict(getattr(model, "names", {}) or {})
    log(f"model loaded: {model_path.name}  [task={args.task}]")
    if class_names:
        log("   classes: " + ", ".join(f"{i}={n}" for i, n in sorted(class_names.items())))
        if args.target_class is not None:
            log(f"   FIRING ONLY ON class {args.target_class} "
                f"({class_names.get(args.target_class, '?')})")
        else:
            log("   firing on ANY class (spray whatever you find)")
    if backend == "NCNN":
        baked = ncnn_export_imgsz(model_path)
        if baked is not None and baked != args.imgsz:
            log(f"!! NCNN export was BUILT for imgsz={baked}, but --imgsz={args.imgsz}")
            log( "   An NCNN export runs at one fixed size. Running it at a")
            log( "   different one produces wrong boxes and bogus confidences.")
            log(f"   Using {baked} for this run so the geometry matches.")
            log(f"   To actually run at {args.imgsz}, rebuild the export to match:")
            log(f"     cd {MODEL_PATH.parent} && yolo export "
                f"model={MODEL_PATH.name} format=ncnn imgsz={args.imgsz}")
            args.imgsz = baked

    if backend == "PyTorch":
        expect = MODEL_PATH.with_name(MODEL_PATH.stem + "_ncnn_model")
        if expect.is_dir():
            log(f"   NOTE: running PyTorch even though an NCNN export exists at "
                f"{expect} -- because --model was passed explicitly.")
        else:
            log(f"   NOTE: PyTorch backend -- no NCNN export found at {expect}")
            log( "   Build it ON THE PI (macOS pip install ncnn fails, exit 126):")
            log(f"     cd {MODEL_PATH.parent} && yolo export "
                f"model={MODEL_PATH.name} format=ncnn")
            log( "   Expect roughly 2-3x the frame rate afterwards.")

    try:
        from picamera2 import Picamera2
    except ImportError:
        log("!! picamera2 not importable. The venv can't see system packages:")
        log("   sed -i 's/include-system-site-packages = false/"
            "include-system-site-packages = true/' ~/yolo-env/pyvenv.cfg")
        return 1

    cam = Picamera2()
    cam.configure(cam.create_video_configuration(
        main={"size": (args.width, args.height), "format": "RGB888"},
        buffer_count=4))
    cam.start()

    if args.shutter > 0:
        try:
            cam.set_controls({
                "ExposureTime": int(args.shutter),
                "AnalogueGain": float(args.gain),
                "FrameDurationLimits": (int(args.shutter), 33333),
            })
            log(f"camera up {args.width}x{args.height}, shutter "
                f"{args.shutter}us (~1/{int(1e6/args.shutter)}s), gain {args.gain}")
        except Exception as e:
            log(f"   (camera controls rejected: {e} -- using auto exposure)")
    else:
        log(f"camera up {args.width}x{args.height}, auto exposure")

    time.sleep(1.0)
    grabber = FrameGrabber(cam)
    grabber.start()

    pump = Pump(live=args.live, spray_seconds=args.spray)
    atexit.register(pump.off)

    stop = {"now": False}

    def handle_signal(signum, _frame):
        log(f"signal {signum} -- shutting down")
        stop["now"] = True

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    session_dir = None
    if args.save_frames:
        session_dir = Path(args.event_dir).expanduser() / \
            f"session_{datetime.now():%Y%m%d_%H%M%S}"
        session_dir.mkdir(parents=True, exist_ok=True)
        log(f"saving spray-event frames -> {session_dir}")

    started = time.monotonic()
    gate = SprayGate(confirm=args.confirm, clear_frames=args.clear_frames,
                     cooldown=args.cooldown, max_sprays=args.max_sprays,
                     startup_grace=args.startup_grace,
                     require_clear=args.require_clear, started=started)
    sprays = 0
    inferences = 0
    infer_time_total = 0.0
    stat_mark = time.monotonic()
    stat_frames = 0

    if not ready_selftest(grabber, model, pump, args):
        log("!! STARTUP SELF-TEST FAILED -- exiting so systemd retries")
        pump.off()
        grabber.stop()
        try:
            cam.stop(); cam.close()
        except Exception:
            pass
        return 1

    log("=" * 66)
    log(f"SCANNING  backend={backend}  imgsz={args.imgsz}  conf>={args.conf}")
    log(f"spray={pump.spray_seconds}s  cooldown={args.cooldown}s  "
        f"confirm={args.confirm}  re-arm-on-clear="
        f"{'ON' if args.require_clear else 'OFF'}  max={args.max_sprays}")
    log("=" * 66)

    try:
        while not stop["now"]:
            frame, age = grabber.latest()
            if frame is None:
                time.sleep(0.02)
                continue
            if args.swap_channels:
                frame = frame[:, :, ::-1]

            t0 = time.perf_counter()
            result = model.predict(frame, imgsz=args.imgsz, verbose=False)[0]
            infer_ms = (time.perf_counter() - t0) * 1000.0
            inferences += 1
            infer_time_total += infer_ms
            stat_frames += 1

            hits = extract_detections(result, args.conf, args.target_class)
            now = time.monotonic()

            if now - stat_mark >= 10.0:
                fps = stat_frames / (now - stat_mark)
                msg = (f"   ...{fps:.1f} fps | infer "
                       f"{infer_time_total / max(inferences,1):.0f}ms avg | "
                       f"frame age {age*1000:.0f}ms | {sprays} sprays")
                if args.profile:
                    msg += f" | captured {grabber.captured}"
                    t = throttle_status()
                    if t:
                        msg += f" | WARN {t}"
                log(msg)
                stat_mark, stat_frames = now, 0

            decision = gate.update(bool(hits), now)
            if decision != "fire":
                continue

            cx, cy, conf, cls = max(hits, key=lambda d: d[2])

            sprays += 1
            cname = class_names.get(cls, cls)
            log(f">>> TARGET {cname} conf={conf:.2f} at ({cx:.0f},{cy:.0f}) "
                f"[frame {age*1000:.0f}ms old] -- SPRAY #{sprays}")

            if session_dir is not None:
                try:
                    import cv2
                    cv2.imwrite(str(session_dir /
                        f"spray{sprays:03d}_{datetime.now():%H%M%S}"
                        f"_conf{conf:.2f}.jpg"), result.plot())
                except Exception as e:
                    log(f"   (couldn't save frame: {e})")

            pump.fire()
            gate.note_fired(time.monotonic())
            log(f"    cooldown {args.cooldown}s"
                + (" + waiting for frame to clear" if args.require_clear else ""))

    except Exception as e:
        log(f"!! ERROR: {e}")
        raise
    finally:
        pump.off()
        grabber.stop()
        try:
            cam.stop(); cam.close()
        except Exception:
            pass
        elapsed = time.monotonic() - started
        log("=" * 66)
        log(f"STOPPED after {elapsed:.0f}s -- {inferences} inferences "
            f"({inferences/max(elapsed,1):.1f} fps), "
            f"{min(sprays, args.max_sprays)} sprays")
        if inferences:
            log(f"mean inference {infer_time_total/inferences:.0f}ms  "
                f"[backend {backend}, imgsz {args.imgsz}]")
        t = throttle_status()
        if t:
            log(f"WARN Pi health: {t}")
        log("pump relay forced OFF")

    return 0


def check_camera() -> int:
    try:
        from picamera2 import Picamera2
    except ImportError:
        log("!! picamera2 not importable in this interpreter.")
        return 1
    for i, info in enumerate(Picamera2.global_camera_info()):
        log(f"camera {i}: {info}")
    t = throttle_status()
    log(f"Pi health: {t}" if t else "Pi health: OK (no throttling flags)")
    return 0


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="EcoVision detect-and-spray loop (v2).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    p.add_argument("--live", action="store_true",
                   help="actually energize the relay (default: dry run)")
    p.add_argument("--model", default=None,
                   help=f"path to .pt or a *_ncnn_model dir. Default: "
                        f"{MODEL_PATH.parent}/ , preferring the NCNN export "
                        f"over the .pt when it is present. Pass the .pt "
                        f"explicitly to force the PyTorch backend.")
    p.add_argument("--task", choices=["detect", "obb"], default="detect",
                   help="detect for the 4-class model; obb only for the old "
                        "adults_obb_v1 placeholder")
    p.add_argument("--conf", type=float, default=CONF_THRESHOLD)
    p.add_argument("--target-class", type=int, default=TARGET_CLASS)

    p.add_argument("--spray", type=float, default=SPRAY_SECONDS,
                   help=f"burst length (hard max {ABSOLUTE_MAX_SPRAY_S}s)")
    p.add_argument("--cooldown", type=float, default=COOLDOWN_SECONDS)
    p.add_argument("--confirm", type=int, default=CONFIRM_FRAMES)
    p.add_argument("--clear-frames", type=int, default=CLEAR_FRAMES)
    p.add_argument("--no-require-clear", dest="require_clear",
                   action="store_false")
    p.add_argument("--max-sprays", type=int, default=MAX_SPRAYS)
    p.add_argument("--startup-grace", type=float, default=STARTUP_GRACE)

    p.add_argument("--width", type=int, default=FRAME_W)
    p.add_argument("--height", type=int, default=FRAME_H)
    p.add_argument("--imgsz", type=int, default=IMGSZ)
    p.add_argument("--shutter", type=int, default=SHUTTER_US,
                   help="max exposure in microseconds; 0 = auto. Lower = less "
                        "motion blur. 4000us ~ 1/250s")
    p.add_argument("--gain", type=float, default=4.0,
                   help="analogue gain, to compensate for a short shutter")
    p.add_argument("--swap-channels", action="store_true",
                   help="flip RGB/BGR if detections look poor vs. the Mac")

    p.add_argument("--no-ready-click", dest="ready_click",
                   action="store_false",
                   help="skip the one-click armed signal at startup")

    p.add_argument("--save-frames", action="store_true")
    p.add_argument("--event-dir", default=str(EVENT_DIR))
    p.add_argument("--profile", action="store_true",
                   help="extra timing detail + thermal throttling warnings")
    p.add_argument("--list-cameras", action="store_true")

    p.set_defaults(require_clear=True, ready_click=True)
    return p.parse_args(argv)


if __name__ == "__main__":
    a = parse_args()
    sys.exit(check_camera() if a.list_cameras else run(a))
