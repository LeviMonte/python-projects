# MIT License -- see LICENSE file.
"""The six guided calibration steps.

Every step:
* prints what it's about to do before doing it,
* accepts file input (--image/--dir) so it also works off the drone,
* saves its results immediately via CalibrationStore (resumable),
* never overwrites an existing good step without confirmation.

Interactive pixel picks use an OpenCV window when a display is available and
fall back to typed coordinates when not (headless Pi over SSH).
"""

from __future__ import annotations

import glob
import os
import time
from pathlib import Path

import numpy as np

from .store import CalibrationStore


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def _cv2():
    try:
        import cv2
        return cv2
    except ImportError:
        raise SystemExit(
            "OpenCV required for this step: pip install opencv-python-headless "
            "(inside the venv).")


def _load_images(dir_or_glob: str) -> list[tuple[str, np.ndarray]]:
    cv2 = _cv2()
    if os.path.isdir(dir_or_glob):
        paths = sorted(glob.glob(os.path.join(dir_or_glob, "*")))
    else:
        paths = sorted(glob.glob(dir_or_glob))
    out = []
    for p in paths:
        img = cv2.imread(p)
        if img is not None:
            out.append((p, img))
    if not out:
        raise SystemExit(f"no readable images at {dir_or_glob}")
    return out


def _capture_frames_live(n: int, width: int, height: int, delay_s: float = 1.0):
    """Capture n frames from the Pi camera, with a countdown between them."""
    from ..camera import open_camera
    cam = open_camera(width, height)
    frames = []
    try:
        for i in range(n):
            input(f"  [{i + 1}/{n}] move the board, then press Enter to capture...")
            time.sleep(delay_s)
            rgb = cam.capture()
            frames.append(rgb[:, :, ::-1].copy())  # RGB -> BGR for OpenCV
            print("  captured.")
    finally:
        cam.close()
    return frames


def _display_available() -> bool:
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def _pick_point(img_bgr: np.ndarray, prompt: str) -> tuple[float, float]:
    """Click a point in the image; typed-coordinate fallback when headless."""
    cv2 = _cv2()
    if _display_available():
        picked: list[tuple[int, int]] = []

        def on_mouse(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN:
                picked.append((x, y))

        win = "ecovision-calibrate (click the point, then any key)"
        print(f"  {prompt} -- click it in the window.")
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(win, on_mouse)
        cv2.imshow(win, img_bgr)
        while not picked:
            if cv2.waitKey(50) == 27:  # ESC -> manual entry
                break
        cv2.destroyWindow(win)
        if picked:
            return float(picked[-1][0]), float(picked[-1][1])
    print(f"  {prompt}")
    raw = input("  enter pixel as 'u,v': ").strip()
    u, v = (float(x) for x in raw.split(","))
    return u, v


def _detect_dyed_blob(before_bgr: np.ndarray, after_bgr: np.ndarray,
                      ) -> tuple[float, float, float] | None:
    """Auto-detect the dyed-water wet spot: largest changed region between
    the before/after frames. Returns (u, v, radius_px) or None."""
    cv2 = _cv2()
    diff = cv2.absdiff(after_bgr, before_bgr)
    gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 30, 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    if cv2.contourArea(c) < 25:
        return None
    (u, v), r = cv2.minEnclosingCircle(c)
    return float(u), float(v), float(r)


def _ask_float(prompt: str, default: float | None = None) -> float:
    sfx = f" [{default}]" if default is not None else ""
    while True:
        raw = input(f"  {prompt}{sfx}: ").strip()
        if not raw and default is not None:
            return float(default)
        try:
            return float(raw)
        except ValueError:
            print("  not a number, try again.")


# --------------------------------------------------------------------------
# Step 1: camera intrinsics
# --------------------------------------------------------------------------

def step_intrinsics(store: CalibrationStore, args) -> None:
    print("""
== Step 1/6: camera intrinsics =====================================
Measures focal length (fx, fy), principal point, and lens distortion
using a printed chessboard. Print a 9x6 inner-corner chessboard (or
pass --board COLSxROWS), tape it FLAT to something rigid, and capture
~15 views: near/far, all four corners of the frame, tilted views.
Coverage across the whole image matters more than the number of shots.
====================================================================""")
    if not store.confirm_overwrite("intrinsics"):
        print("  keeping existing intrinsics.")
        return
    cv2 = _cv2()

    cols, rows = (int(x) for x in args.board.lower().split("x"))
    square_m = args.square_size_m

    if args.dir:
        images = [img for _, img in _load_images(args.dir)]
    else:
        images = _capture_frames_live(args.frames, args.width, args.height)

    pattern = (cols, rows)
    objp = np.zeros((cols * rows, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_m

    obj_points, img_points = [], []
    h, w = images[0].shape[:2]
    coverage = np.zeros((3, 3), dtype=int)  # 3x3 image-region coverage grid

    for i, img in enumerate(images):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCorners(gray, pattern, None)
        if not found:
            print(f"  frame {i + 1}: board NOT found -- skipped")
            continue
        corners = cv2.cornerSubPix(
            gray, corners, (11, 11), (-1, -1),
            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3))
        obj_points.append(objp)
        img_points.append(corners)
        cu, cvv = corners.mean(axis=0).ravel()
        coverage[min(2, int(cvv / h * 3)), min(2, int(cu / w * 3))] += 1
        print(f"  frame {i + 1}: board found "
              f"(region row{int(cvv / h * 3)},col{int(cu / w * 3)})")

    print("\n  coverage grid (frames per image region):")
    for r in coverage:
        print("   ", " ".join(f"{c:2d}" for c in r))
    if (coverage == 0).sum() > 3:
        print("  WARNING: poor coverage -- consider recapturing with the "
              "board in the empty regions.")
    if len(obj_points) < 8:
        raise SystemExit(f"  only {len(obj_points)} usable frames (<8) -- "
                         "capture more and re-run this step.")

    rms, mtx, dist, _, _ = cv2.calibrateCamera(
        obj_points, img_points, (w, h), None, None)
    print(f"\n  RMS reprojection error: {rms:.3f} px")
    if rms >= args.max_reprojection_error:
        raise SystemExit(
            f"  REJECTED: reprojection error {rms:.3f} >= "
            f"{args.max_reprojection_error} px. The board may not be flat, "
            "or coverage is poor. Recapture and re-run.")

    store.save_step("intrinsics", {
        "fx": float(mtx[0, 0]), "fy": float(mtx[1, 1]),
        "cx0": float(mtx[0, 2]), "cy0": float(mtx[1, 2]),
        "dist_coeffs": [float(d) for d in dist.ravel()[:5]],
        "reprojection_error_px": float(rms),
        "image_width": int(w), "image_height": int(h),
        "board": args.board, "square_size_m": square_m,
        "frames_used": len(obj_points),
    })


# --------------------------------------------------------------------------
# Step 2: camera -> nozzle offset
# --------------------------------------------------------------------------

def step_offset(store: CalibrationStore, args) -> None:
    print("""
== Step 2/6: camera -> nozzle offset ===============================
The aim math targets the NOZZLE, not the lens. Measure the lever arm
from the camera's optical center (middle of the lens) to the nozzle
TIP with a ruler/calipers, in CAMERA-frame axes:
    +x = image RIGHT   (drone's right, forward-facing camera)
    +y = image DOWN
    +z = OPTICAL AXIS forward (toward the tree)
Example: nozzle 3 cm right, 8 cm below, 2 cm ahead -> 0.03, 0.08, 0.02
====================================================================""")
    if not store.confirm_overwrite("nozzle_offset"):
        print("  keeping existing offset.")
        return
    x = _ask_float("offset x (m, + = nozzle RIGHT of lens)", 0.0)
    y = _ask_float("offset y (m, + = nozzle BELOW lens)", 0.0)
    z = _ask_float("offset z (m, + = nozzle AHEAD of lens)", 0.0)
    print("\n  Camera mount misalignment (deg). If the camera is mounted "
          "square to the airframe, accept 0 0 0.")
    roll = _ask_float("mount roll (deg)", 0.0)
    pitch = _ask_float("mount pitch (deg)", 0.0)
    yaw = _ask_float("mount yaw (deg)", 0.0)

    print("\n  Verification (recommended): place any small marker at a "
          "measured distance straight ahead of the NOZZLE, and check in a "
          "captured frame that it appears offset from image center by "
          "roughly the lever arm you entered. Skip with Enter.")
    input("  press Enter when done (or to skip)...")

    store.save_step("nozzle_offset", {
        "offset_m": [x, y, z],
        "camera_mount_rpy_deg": [roll, pitch, yaw],
    })


# --------------------------------------------------------------------------
# Step 3: impact-point ("spray hits here") mapping
# --------------------------------------------------------------------------

def step_impact(store: CalibrationStore, args) -> None:
    print(f"""
== Step 3/6: impact-point mapping ==================================
THE core calibration: at each standoff distance, fire dyed water at
paper and record WHERE IN THE IMAGE the spray actually lands. The
runtime interpolates these to know its aim point at any distance.

Distances: {args.distances} m. For each one:
  1. rig the drone on the bench, tank with dyed water, paper target
     square-on at the distance (measure lens -> paper with a tape)
  2. the tool captures a BEFORE frame
  3. the pump fires (~{args.fire_duration}s) -- or you fire manually with
     'python3 pump_control.py {args.fire_duration}' if --no-fire
  4. the tool captures an AFTER frame and auto-detects the wet spot
     (you confirm or click/enter it manually)
PROPS OFF. This is a bench procedure.
====================================================================""")
    if not store.confirm_overwrite("impact_map"):
        print("  keeping existing impact map.")
        return

    use_camera = not args.image_pairs
    pairs: list[tuple[np.ndarray, np.ndarray]] = []
    if args.image_pairs:
        # offline mode: --image-pairs before1,after1,before2,after2,...
        cv2 = _cv2()
        paths = args.image_pairs.split(",")
        if len(paths) != 2 * len(args.distances):
            raise SystemExit("need one before,after image pair per distance")
        for i in range(0, len(paths), 2):
            pairs.append((cv2.imread(paths[i]), cv2.imread(paths[i + 1])))

    points = []
    for i, dist_m in enumerate(args.distances):
        print(f"\n  --- distance {dist_m} m ({i + 1}/{len(args.distances)}) ---")
        if use_camera:
            input(f"  position the paper at {dist_m} m and press Enter...")
            from ..camera import open_camera
            cam = open_camera(args.width, args.height)
            try:
                before = cam.capture()[:, :, ::-1].copy()
                if args.no_fire:
                    input("  fire the pump manually now, then press Enter...")
                else:
                    from ..spray.pump import PumpController
                    pump = PumpController(args.fire_duration, 0, 999,
                                          dry_fire=False)
                    pump.fire()
                time.sleep(1.0)  # let droplets land / soak
                after = cam.capture()[:, :, ::-1].copy()
            finally:
                cam.close()
        else:
            before, after = pairs[i]

        blob = _detect_dyed_blob(before, after)
        if blob is not None:
            u, v, r = blob
            print(f"  auto-detected wet spot at ({u:.0f}, {v:.0f}), "
                  f"radius {r:.0f} px")
            if input("  accept? [Y/n] ").strip().lower() in ("", "y", "yes"):
                points.append({"distance_m": float(dist_m), "u": u, "v": v,
                               "dispersion_radius_px": r})
                continue
        u, v = _pick_point(after, "where did the spray land (wet-spot center)?")
        r = _ask_float("dispersion radius (px, spread of the spot)", 20.0)
        points.append({"distance_m": float(dist_m), "u": u, "v": v,
                       "dispersion_radius_px": r})

    store.save_step("impact_map", {"points": points})
    print("\n  impact map:")
    for p in points:
        print(f"    {p['distance_m']:.2f} m -> pixel "
              f"({p['u']:.0f}, {p['v']:.0f}), spread {p['dispersion_radius_px']:.0f} px")


# --------------------------------------------------------------------------
# Step 4: depth calibration
# --------------------------------------------------------------------------

def step_depth(store: CalibrationStore, args) -> None:
    print(f"""
== Step 4/6: depth (monocular size) calibration ====================
Fits Z = size_scale * (target_size_m * fx) / pixel_size using a target
of KNOWN size at the measured distances ({args.distances} m). Use a
printed egg-mass photo (or a real one) and measure its true long axis.
At each distance you'll mark the target's two long-axis endpoints in a
captured frame (or type the pixel length if you know it).
If a MAVLink rangefinder is installed later, the runtime prefers it
automatically -- this fit stays as the fallback.
====================================================================""")
    if not store.confirm_overwrite("depth"):
        print("  keeping existing depth calibration.")
        return
    intr = store.get_step("intrinsics")
    if intr is None:
        raise SystemExit("  run 'ecovision-calibrate intrinsics' first -- "
                         "depth needs fx.")
    fx = intr["fx"]

    size_m = _ask_float("true target long-axis size (m)", args.target_size_m)
    samples = []
    for dist_m in args.distances:
        print(f"\n  --- distance {dist_m} m ---")
        if args.no_camera:
            px = _ask_float(f"measured pixel length of target at {dist_m} m")
        else:
            input(f"  place the target at {dist_m} m, press Enter to capture...")
            from ..camera import open_camera
            cam = open_camera(args.width, args.height)
            try:
                frame = cam.capture()[:, :, ::-1].copy()
            finally:
                cam.close()
            u1, v1 = _pick_point(frame, "target long-axis endpoint 1")
            u2, v2 = _pick_point(frame, "target long-axis endpoint 2")
            px = float(np.hypot(u2 - u1, v2 - v1))
            print(f"  pixel length: {px:.1f}")
        samples.append((float(dist_m), px))

    from ..geometry.depth import fit_size_scale
    scale = fit_size_scale(samples, fx=fx, target_size_m=size_m)
    print(f"\n  fitted size_scale = {scale:.4f} "
          "(1.0 = ideal pinhole; large deviation means a measurement issue)")
    residuals = [abs(z - scale * size_m * fx / px) for z, px in samples]
    print(f"  residuals (m): {['%.3f' % r for r in residuals]}")
    if max(residuals) > 0.15:
        print("  WARNING: residual > 15 cm -- depth estimates will be rough. "
              "Re-measure distances/pixels if possible.")

    store.save_step("depth", {
        "target_size_m": size_m,
        "size_scale": float(scale),
        "samples": [{"distance_m": d, "pixel_long_side": p}
                    for d, p in samples],
        "max_residual_m": float(max(residuals)),
    })


# --------------------------------------------------------------------------
# Step 5: latency calibration
# --------------------------------------------------------------------------

def step_latency(store: CalibrationStore, args) -> None:
    print("""
== Step 5/6: latency calibration (recommended) =====================
Measures the delay from "frame captured" to "water on target":
capture + inference + command + relay + pump spin-up + fluid travel.
The runtime uses it to size the cooldown and (later) lead moving aims.

Automatic mode: paper at ~30 cm, the tool starts a capture loop, fires
the pump, and finds the first frame where the wet spot appears.
Manual mode (--manual): film a fire at 60/120 fps with your phone,
count frames from relay click to first droplet on paper, enter seconds.
====================================================================""")
    if not store.confirm_overwrite("latency"):
        print("  keeping existing latency.")
        return

    if args.manual:
        total = _ask_float("measured total latency (s)", 0.5)
        breakdown = {}
    else:
        from ..camera import open_camera
        from ..spray.pump import PumpController
        input("  paper target at ~30 cm, dyed water loaded. Enter to start...")
        cam = open_camera(args.width, args.height)
        try:
            base = cam.capture()[:, :, ::-1].copy()
            pump = PumpController(args.fire_duration, 0, 999, dry_fire=False)
            t0 = time.monotonic()
            pump.fire()  # blocks for the duration; droplets are in flight
            found_at = None
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                frame = cam.capture()[:, :, ::-1].copy()
                t = time.monotonic()
                if _detect_dyed_blob(base, frame) is not None:
                    found_at = t
                    break
            if found_at is None:
                raise SystemExit("  no wet spot detected within 5 s -- check "
                                 "dye contrast, or use --manual.")
            total = found_at - t0
            breakdown = {"note": "fire-command to first wet frame; includes "
                                 "pump run time of "
                                 f"{args.fire_duration}s"}
        finally:
            cam.close()

    print(f"  total latency: {total:.3f} s")
    store.save_step("latency", {"total_latency_s": float(total), **breakdown})


# --------------------------------------------------------------------------
# Step 6: validation pass
# --------------------------------------------------------------------------

def step_validate(store: CalibrationStore, args) -> None:
    print("""
== Step 6/6: validation (end-to-end dry run) =======================
Loads the full calibration exactly as the runtime will, places a
synthetic detection at the calibrated aim point, and checks the whole
pipeline (undistort -> angles -> depth -> body error -> command) is
consistent: at the aim point + standoff the commanded correction must
be ~zero, and offsetting the detection must command a correction in
the right direction. Then (optional) a live dry-fire alignment check
against a printed egg-mass target.
====================================================================""")
    errors = [e for e in store.validation_errors()
              if "latency" not in e and "validation" not in e]
    if errors:
        print("  calibration incomplete -- fix these first:")
        for e in errors:
            print(f"    - {e}")
        raise SystemExit(1)

    from ..config import Calibration, AppConfig
    from ..geometry.transforms import body_error_from_pixel
    from ..spray.aimpoint import aim_point_for_distance

    cal = Calibration.from_dict(store.data)
    cfg = AppConfig.from_file(args.config)

    checks: list[tuple[str, bool, str]] = []

    # 1) at aim point + standoff, error must be ~0
    aim = aim_point_for_distance(cal.impact_points, cfg.standoff_m)
    ok = aim is not None
    checks.append(("aim point exists at standoff", ok,
                   f"standoff {cfg.standoff_m} m in calibrated range "
                   f"[{cal.min_calibrated_distance_m}, "
                   f"{cal.max_calibrated_distance_m}]"))
    if ok:
        u, v, _ = aim
        err = body_error_from_pixel(
            u, v, u, v, cfg.standoff_m,
            cal.fx, cal.fy, cal.cx0, cal.cy0, cal.dist_coeffs,
            cal.camera_mount_rpy_deg, cfg.standoff_m)
        mag = float(np.linalg.norm(err))
        checks.append(("zero error at aim point", mag < 1e-6,
                       f"|err| = {mag:.2e} m"))

        # 2) direction sanity: detection 100 px right of aim -> +body-y error
        err_r = body_error_from_pixel(
            u + 100, v, u, v, cfg.standoff_m,
            cal.fx, cal.fy, cal.cx0, cal.cy0, cal.dist_coeffs,
            cal.camera_mount_rpy_deg, cfg.standoff_m)
        checks.append(("right offset -> move right", err_r[1] > 0,
                       f"body-y err = {err_r[1]:+.3f} m"))
        err_d = body_error_from_pixel(
            u, v + 100, u, v, cfg.standoff_m,
            cal.fx, cal.fy, cal.cx0, cal.cy0, cal.dist_coeffs,
            cal.camera_mount_rpy_deg, cfg.standoff_m)
        checks.append(("below offset -> move down", err_d[2] > 0,
                       f"body-z err = {err_d[2]:+.3f} m"))

        # 3) too-far target -> move forward
        err_f = body_error_from_pixel(
            u, v, u, v, cfg.standoff_m + 0.2,
            cal.fx, cal.fy, cal.cx0, cal.cy0, cal.dist_coeffs,
            cal.camera_mount_rpy_deg, cfg.standoff_m)
        checks.append(("far target -> move forward", err_f[0] > 0,
                       f"body-x err = {err_f[0]:+.3f} m"))

    print()
    passed = True
    for name, ok, detail in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}  ({detail})")
        passed &= ok

    store.save_step("validation", {
        "passed": bool(passed),
        "checks": [{"name": n, "ok": bool(o), "detail": d}
                   for n, o, d in checks],
    })
    print(f"\n  validation {'PASSED' if passed else 'FAILED'}.")
    if passed:
        print("  You can now run: ecovision-target  (bench mode is the default)")
    else:
        raise SystemExit(1)
