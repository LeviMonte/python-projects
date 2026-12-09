#!/usr/bin/env python3
"""
bench_inference.py -- measure what actually makes inference faster on the Pi.

Runs every available backend across a sweep of input sizes and prints a table.
The point is to pick --imgsz from data instead of guessing: cost scales roughly
with the square of imgsz, but accuracy falls off a cliff somewhere, and where
that cliff sits depends on how big a lanternfly is in your frame.

Usage (on the Pi, in the venv):
    python3 ~/ecovision/bench_inference.py
    python3 ~/ecovision/bench_inference.py --sizes 320 416 640 --runs 15
    python3 ~/ecovision/bench_inference.py --image ~/ecovision/test_images/x.jpg

With --image it also reports how many detections each config finds, which is
the accuracy half of the tradeoff. A config that's fast and sees nothing is
not a win.
"""

from __future__ import annotations

import argparse
import statistics
import subprocess
import time
from pathlib import Path

import numpy as np

MODELS = {
    "PyTorch": Path.home() / "ecovision" / "models" / "adults_obb_v1.pt",
    "NCNN":    Path.home() / "ecovision" / "models" / "adults_obb_v1_ncnn_model",
}


def temp_c() -> str:
    try:
        out = subprocess.run(["vcgencmd", "measure_temp"],
                             capture_output=True, text=True, timeout=2).stdout
        return out.strip().replace("temp=", "")
    except Exception:
        return "?"


def bench(model, frame, imgsz, runs, warmup=3):
    for _ in range(warmup):
        model.predict(frame, imgsz=imgsz, verbose=False)
    times, ndet = [], 0
    for _ in range(runs):
        t0 = time.perf_counter()
        r = model.predict(frame, imgsz=imgsz, verbose=False)[0]
        times.append((time.perf_counter() - t0) * 1000.0)
        obb = getattr(r, "obb", None)
        boxes = getattr(r, "boxes", None)
        ndet = len(obb) if obb is not None else (len(boxes) if boxes is not None else 0)
    return times, ndet


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[320, 416, 512, 640])
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--image", default=None,
                    help="real image; also reports detection counts")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    args = ap.parse_args()

    from ultralytics import YOLO

    if args.image:
        import cv2
        frame = cv2.imread(str(Path(args.image).expanduser()))
        if frame is None:
            raise SystemExit(f"couldn't read {args.image}")
        print(f"image: {args.image}  {frame.shape[1]}x{frame.shape[0]}")
    else:
        frame = np.random.randint(0, 255, (args.height, args.width, 3), dtype=np.uint8)
        print(f"synthetic frame {args.width}x{args.height} "
              f"(timing only -- detection counts meaningless)")

    print(f"start temp {temp_c()}   runs/config {args.runs}\n")

    header = f"{'backend':<9} {'imgsz':>6} {'mean ms':>9} {'median':>8} {'fps':>7}"
    if args.image:
        header += f" {'dets':>5}"
    print(header)
    print("-" * len(header))

    best = None
    for name, path in MODELS.items():
        if not path.exists():
            print(f"{name:<9} {'--':>6}   not found ({path.name})")
            continue
        model = YOLO(str(path), task="obb")
        for size in args.sizes:
            try:
                times, ndet = bench(model, frame, size, args.runs)
            except Exception as e:
                print(f"{name:<9} {size:>6}   failed: {e}")
                continue
            mean, med = statistics.mean(times), statistics.median(times)
            fps = 1000.0 / mean
            row = f"{name:<9} {size:>6} {mean:>9.0f} {med:>8.0f} {fps:>7.2f}"
            if args.image:
                row += f" {ndet:>5}"
            print(row)
            if best is None or mean < best[2]:
                best = (name, size, mean)

    print(f"\nend temp {temp_c()}")
    try:
        thr = subprocess.run(["vcgencmd", "get_throttled"],
                             capture_output=True, text=True, timeout=2).stdout.strip()
        print(thr)
        if thr != "throttled=0x0":
            print("⚠  throttling flags set -- these numbers are pessimistic, and "
                  "cooling will buy you more than tuning will.")
    except Exception:
        pass

    if best:
        print(f"\nfastest: {best[0]} @ imgsz {best[1]}  ({best[2]:.0f} ms, "
              f"{1000/best[2]:.1f} fps)")
        print("Run with --image on a real lanternfly photo before committing —")
        print("the fastest config is only the right one if it still detects.")


if __name__ == "__main__":
    main()
