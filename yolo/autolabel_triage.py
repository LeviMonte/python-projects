#!/usr/bin/env python3
"""
autolabel_triage.py -- pre-label unlabeled images and sort them by how much
your attention is worth on each one.

This is a LABELING ASSISTANT, not an auto-labeler. It writes predictions in
YOLO format so Roboflow (or any tool) can import them as a starting point, and
it splits the images into review buckets so the expensive manual work lands
where it actually buys something.

WHY BUCKETS INSTEAD OF JUST LABELING EVERYTHING
    A high-confidence detection teaches the model almost nothing -- it already
    knew that. The images it's UNSURE about are the ones carrying new
    information. Sorting by uncertainty makes each hour of review worth several
    hours of blind labeling.

    The no-detection bucket matters most and is the easiest to skip. An image
    with an egg mass the model missed, imported with an empty label file, is a
    positive example relabeled as background -- it actively teaches the model
    to ignore hard cases. REVIEW THAT BUCKET. Do not import it unchecked.

BUCKETS (written to <out>/buckets/)
    no_detection/   model found nothing. Highest value, highest risk. Either a
                    genuine negative or exactly the hard case you need.
    needs_work/     low confidence, or a suspicious number of detections.
    quick_check/    confident and clean. Glance, accept, move on.

USAGE
    python3 autolabel_triage.py --model runs/detect/train/weights/best.pt \\
                                --images ~/eggs/unlabeled \\
                                --out ~/eggs/triage

    # OBB model (current adults_obb_v1 style)
    python3 autolabel_triage.py --model best.pt --images imgs/ --out t/ --task obb

    # tighter accept bar
    python3 autolabel_triage.py ... --high-conf 0.85 --low-conf 0.5

OUTPUT
    <out>/labels/*.txt      YOLO-format predictions (import these)
    <out>/manifest.csv      per-image stats + bucket assignment
    <out>/buckets/<name>/   copies (or symlinks with --link) for reviewing
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
from collections import Counter
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def find_images(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*")
                  if p.suffix.lower() in IMAGE_EXTS and p.is_file())


def yolo_lines(result, task: str) -> tuple[list[str], list[float]]:
    """YOLO-format label lines (normalized) + the confidences behind them."""
    lines, confs = [], []

    if task == "obb":
        obb = getattr(result, "obb", None)
        if obb is None or len(obb) == 0:
            return lines, confs
        # xyxyxyxyn: (N, 4, 2) normalized corners -- the YOLO OBB label format
        pts = obb.xyxyxyxyn.cpu().numpy()
        cls = obb.cls.cpu().numpy()
        cf = obb.conf.cpu().numpy()
        for i in range(len(pts)):
            coords = " ".join(f"{v:.6f}" for v in pts[i].reshape(-1))
            lines.append(f"{int(cls[i])} {coords}")
            confs.append(float(cf[i]))
    else:
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return lines, confs
        xywhn = boxes.xywhn.cpu().numpy()
        cls = boxes.cls.cpu().numpy()
        cf = boxes.conf.cpu().numpy()
        for i in range(len(xywhn)):
            x, y, w, h = (float(v) for v in xywhn[i])
            lines.append(f"{int(cls[i])} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")
            confs.append(float(cf[i]))

    return lines, confs


def bucket_for(confs: list[float], args) -> str:
    if not confs:
        return "no_detection"
    if len(confs) > args.max_expected:
        return "needs_work"          # a pile of boxes usually means confusion
    if min(confs) >= args.high_conf:
        return "quick_check"
    return "needs_work"


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Pre-label images and triage them for review.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--model", required=True, help="trained .pt weights")
    ap.add_argument("--images", required=True, help="directory of unlabeled images")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--task", choices=["detect", "obb"], default="detect")
    ap.add_argument("--conf", type=float, default=0.25,
                    help="prediction floor. Keep this LOW -- a weak box you drag "
                         "into place still beats an empty image")
    ap.add_argument("--high-conf", type=float, default=0.80,
                    help="every detection at or above this -> quick_check")
    ap.add_argument("--max-expected", type=int, default=6,
                    help="more detections than this -> needs_work")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--limit", type=int, default=0, help="process at most N images")
    ap.add_argument("--link", action="store_true",
                    help="symlink into buckets instead of copying (saves disk)")
    args = ap.parse_args()

    img_root = Path(args.images).expanduser()
    out_root = Path(args.out).expanduser()
    if not img_root.is_dir():
        print(f"!! not a directory: {img_root}")
        return 1

    images = find_images(img_root)
    if args.limit:
        images = images[:args.limit]
    if not images:
        print(f"!! no images found under {img_root}")
        return 1

    label_dir = out_root / "labels"
    label_dir.mkdir(parents=True, exist_ok=True)
    bucket_root = out_root / "buckets"
    for b in ("no_detection", "needs_work", "quick_check"):
        (bucket_root / b).mkdir(parents=True, exist_ok=True)

    print(f"loading {args.model} (task={args.task})...")
    from ultralytics import YOLO
    model = YOLO(args.model, task=args.task)

    print(f"{len(images)} images -> {out_root}\n")

    counts = Counter()
    rows = []

    for n, img in enumerate(images, 1):
        try:
            result = model.predict(str(img), imgsz=args.imgsz,
                                   conf=args.conf, verbose=False)[0]
        except Exception as e:
            print(f"  !! {img.name}: {e}")
            counts["error"] += 1
            continue

        lines, confs = yolo_lines(result, args.task)
        (label_dir / f"{img.stem}.txt").write_text("\n".join(lines))

        bucket = bucket_for(confs, args)
        counts[bucket] += 1

        dest = bucket_root / bucket / img.name
        try:
            if args.link:
                if not dest.exists():
                    dest.symlink_to(img.resolve())
            else:
                shutil.copy2(img, dest)
        except Exception as e:
            print(f"  !! couldn't place {img.name}: {e}")

        rows.append({
            "image": img.name,
            "detections": len(confs),
            "max_conf": f"{max(confs):.3f}" if confs else "",
            "min_conf": f"{min(confs):.3f}" if confs else "",
            "bucket": bucket,
        })

        if n % 50 == 0 or n == len(images):
            print(f"  {n}/{len(images)}")

    with (out_root / "manifest.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image", "detections",
                                          "max_conf", "min_conf", "bucket"])
        w.writeheader()
        w.writerows(rows)

    total = sum(counts[b] for b in ("no_detection", "needs_work", "quick_check"))
    print("\n" + "=" * 58)
    print(f"{'bucket':<16}{'count':>8}{'share':>9}   review priority")
    print("-" * 58)
    for b, note in (("no_detection", "FIRST -- misses poison the set"),
                    ("needs_work",   "second -- most information here"),
                    ("quick_check",  "last -- glance and accept")):
        c = counts[b]
        pct = (100.0 * c / total) if total else 0.0
        print(f"{b:<16}{c:>8}{pct:>8.1f}%   {note}")
    if counts["error"]:
        print(f"{'errors':<16}{counts['error']:>8}")
    print("=" * 58)

    print(f"""
labels     {label_dir}
manifest   {out_root / 'manifest.csv'}
buckets    {bucket_root}

⚠️  Review before importing. An image the model missed, imported with an empty
    label file, becomes a positive example labeled as background -- it teaches
    the model to ignore exactly the hard cases you need it to catch. Start with
    no_detection/ and do not skip it.

    Then import <out>/labels/ alongside the images as pre-annotations and
    correct rather than draw.""")
    return 0


if __name__ == "__main__":
    sys.exit(main())
