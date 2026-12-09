#!/usr/bin/env python3
"""
build_dataset.py -- merge the Roboflow egg + fly exports into one 4-class
YOLOv8 detection dataset, correctly.

Three things this handles that a naive merge gets wrong:

 1. FORMAT MISMATCH. The egg export is YOLOv8 *segmentation* (polygons, ~100
    coord pairs per annotation). The fly export is *detection* (cx cy w h).
    Concatenating them produces a dataset YOLO silently misparses. Egg polygons
    are converted to their axis-aligned bounding box here.

 2. NO EGG VALID/TEST SPLIT. The egg export puts all 2058 images in train/.
    Merged as-is you would train on eggs and never validate on them -- no
    per-class egg mAP, nothing for early stopping to see.

 3. AUGMENTATION LEAKAGE. Those 2058 files come from ~641 source images
    (~3.2x augmentation). Splitting them randomly puts augmented copies of the
    same photo in both train and valid, which inflates validation scores and
    hides a broken model. Splits here are made by SOURCE IMAGE -- Roboflow
    encodes it in the filename before '.rf.' -- so every augmentation of one
    photo lands in exactly one split. valid/test keep ONE image per source so
    evaluation isn't counting the same photo repeatedly.

CLASS BALANCE
    Eggs are outnumbered ~5.4:1 by source image. Fly images are subsampled
    toward balance, but ONLY images containing exclusively adults -- every
    image with a nymph in it is kept, because Late Nymph (958 instances) is
    already the thinnest class and blind subsampling would starve it.

USAGE
    python3 build_dataset.py \\
        --eggs  "~/Downloads/Lantern Fly Eggs.v2i.yolov8.zip" \\
        --flies "~/Downloads/Lantern Flies.v1i.yolov8.zip" \\
        --out   ~/ecovision_dataset
"""

from __future__ import annotations

import argparse
import random
import shutil
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

# merged class order: eggs first, then the three fly life stages
CLASSES = [
    "Lantern-Fly-Eggs",
    "Adult Spotted Lanternfly",
    "Early Nymph Spotted Lanternfly",
    "Late Nymph Spotted Lanternfly",
]
EGG_MAP = {0: 0}                  # egg export class 0 -> merged 0
FLY_MAP = {0: 1, 1: 2, 2: 3}      # fly export 0,1,2   -> merged 1,2,3
NYMPH_CLASSES = {2, 3}            # merged ids that must never be subsampled

SPLITS = ("train", "valid", "test")
EGG_SPLIT_RATIO = (0.70, 0.20, 0.10)
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def source_key(name: str) -> str:
    """Group key: everything before Roboflow's '.rf.' hash. All augmentations
    of one photo share this, which is what makes a leak-free split possible."""
    return name.split(".rf.")[0]


def poly_to_box(vals: list[float]) -> tuple[float, float, float, float]:
    """Segmentation polygon (x1 y1 x2 y2 ...) -> normalized cx cy w h."""
    xs, ys = vals[0::2], vals[1::2]
    x0, x1 = max(0.0, min(xs)), min(1.0, max(xs))
    y0, y1 = max(0.0, min(ys)), min(1.0, max(ys))
    return ((x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0)


def convert_label(text: str, class_map: dict[int, int]) -> tuple[list[str], list[int]]:
    """Return (yolo detection lines, merged class ids present)."""
    lines, present = [], []
    for raw in text.splitlines():
        parts = raw.split()
        if len(parts) < 5:
            continue
        try:
            src_cls = int(float(parts[0]))
            vals = [float(v) for v in parts[1:]]
        except ValueError:
            continue
        if src_cls not in class_map:
            continue
        cls = class_map[src_cls]

        if len(vals) == 4:
            cx, cy, w, h = vals
        elif len(vals) >= 6 and len(vals) % 2 == 0:
            cx, cy, w, h = poly_to_box(vals)
        else:
            continue

        if w <= 0 or h <= 0:
            continue
        cx, cy = min(max(cx, 0.0), 1.0), min(max(cy, 0.0), 1.0)
        w, h = min(w, 1.0), min(h, 1.0)
        lines.append(f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
        present.append(cls)
    return lines, present


def unzip(zip_path: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(["unzip", "-qq", "-o", str(zip_path), "-d", str(dest)])
    if r.returncode != 0:
        raise SystemExit(f"unzip failed: {zip_path}")


def collect(root: Path) -> dict[str, list[tuple[Path, Path]]]:
    """{split: [(image, label), ...]} for whatever splits exist."""
    out: dict[str, list[tuple[Path, Path]]] = {}
    for split in SPLITS:
        idir, ldir = root / split / "images", root / split / "labels"
        if not idir.is_dir():
            continue
        pairs = []
        for img in sorted(idir.iterdir()):
            if img.suffix.lower() not in IMAGE_EXTS:
                continue
            lab = ldir / f"{img.stem}.txt"
            if lab.exists():
                pairs.append((img, lab))
        if pairs:
            out[split] = pairs
    return out


def main() -> int:
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--eggs", help="egg export .zip")
    ap.add_argument("--flies", help="fly export .zip")
    ap.add_argument("--eggs-dir", help="already-extracted egg export (skips unzip)")
    ap.add_argument("--flies-dir", help="already-extracted fly export (skips unzip)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--copy", action="store_true",
                    help="copy image files instead of hardlinking. Hardlinks are "
                         "the default: instant, and they use no extra disk")
    ap.add_argument("--fly-ratio", type=float, default=2.0,
                    help="target fly:egg ratio of TRAIN source images. 1.0 is "
                         "strict balance; 2.0 keeps more adult data while still "
                         "stopping eggs from being drowned out")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--keep-temp", action="store_true")
    args = ap.parse_args()

    random.seed(args.seed)
    out = Path(args.out).expanduser()
    if out.exists():
        shutil.rmtree(out)
    for s in SPLITS:
        (out / s / "images").mkdir(parents=True, exist_ok=True)
        (out / s / "labels").mkdir(parents=True, exist_ok=True)

    tmp = None
    if args.eggs_dir and args.flies_dir:
        egg_root, fly_root = (Path(args.eggs_dir).expanduser(),
                              Path(args.flies_dir).expanduser())
        print(f"using pre-extracted:\n  {egg_root}\n  {fly_root}")
    else:
        if not (args.eggs and args.flies):
            raise SystemExit("give --eggs/--flies (zips) or --eggs-dir/--flies-dir")
        tmp = Path(tempfile.mkdtemp(prefix="eco_merge_"))
        print(f"extracting to {tmp} ...", flush=True)
        unzip(Path(args.eggs).expanduser(), tmp / "eggs")
        unzip(Path(args.flies).expanduser(), tmp / "flies")
        egg_root, fly_root = tmp / "eggs", tmp / "flies"

    eggs = collect(egg_root)
    flies = collect(fly_root)
    print(f"eggs  : {{{', '.join(f'{k}:{len(v)}' for k, v in eggs.items())}}}")
    print(f"flies : {{{', '.join(f'{k}:{len(v)}' for k, v in flies.items())}}}")

    # ---------------- eggs: group by source, then split -------------------
    egg_groups: dict[str, list[tuple[Path, Path]]] = defaultdict(list)
    for pairs in eggs.values():
        for img, lab in pairs:
            egg_groups[source_key(img.name)].append((img, lab))

    keys = sorted(egg_groups)
    random.shuffle(keys)
    n = len(keys)
    n_tr = int(n * EGG_SPLIT_RATIO[0])
    n_va = int(n * EGG_SPLIT_RATIO[1])
    egg_split = {
        "train": keys[:n_tr],
        "valid": keys[n_tr:n_tr + n_va],
        "test":  keys[n_tr + n_va:],
    }
    print(f"\neggs: {n} source images -> "
          f"train {len(egg_split['train'])}, valid {len(egg_split['valid'])}, "
          f"test {len(egg_split['test'])}  (split BY SOURCE, no leakage)")

    # ---------------- flies: classify train images, subsample -------------
    fly_train = flies.get("train", [])
    fly_groups: dict[str, list[tuple[Path, Path]]] = defaultdict(list)
    for img, lab in fly_train:
        fly_groups[source_key(img.name)].append((img, lab))

    has_nymph, adult_only = [], []
    for key, items in fly_groups.items():
        _, present = convert_label(items[0][1].read_text(), FLY_MAP)
        (has_nymph if any(c in NYMPH_CLASSES for c in present) else adult_only).append(key)

    target = int(len(egg_split["train"]) * args.fly_ratio)
    room = max(0, target - len(has_nymph))
    random.shuffle(adult_only)
    keep_fly = set(has_nymph) | set(adult_only[:room])

    print(f"flies train: {len(fly_groups)} source images")
    print(f"  {len(has_nymph)} contain a nymph -> ALL KEPT (protects the thin classes)")
    print(f"  {len(adult_only)} adult-only    -> keeping {min(room, len(adult_only))}")
    print(f"  target {target} (= {args.fly_ratio}x the {len(egg_split['train'])} egg train sources)")
    print(f"  -> {len(keep_fly)} fly source images kept for train")

    # ---------------- write everything out --------------------------------
    stats = {s: Counter() for s in SPLITS}
    files = {s: 0 for s in SPLITS}
    empty = 0
    seen: set[str] = set()

    def emit(split: str, img: Path, lab: Path, cmap: dict[int, int], tag: str):
        nonlocal empty
        lines, present = convert_label(lab.read_text(), cmap)
        stem = f"{tag}_{img.stem}"
        if stem in seen:
            return
        seen.add(stem)
        dest = out / split / "images" / f"{stem}{img.suffix}"
        if args.copy:
            shutil.copy2(img, dest)
        else:
            try:
                import os
                os.link(img, dest)          # instant, zero extra disk
            except OSError:
                shutil.copy2(img, dest)     # different filesystem

        (out / split / "labels" / f"{stem}.txt").write_text("\n".join(lines))
        files[split] += 1
        if not lines:
            empty += 1
        stats[split].update(present)

    # eggs -- all augmentations into train; ONE per source into valid/test
    for split, ks in egg_split.items():
        for k in ks:
            items = sorted(egg_groups[k])
            chosen = items if split == "train" else items[:1]
            for img, lab in chosen:
                emit(split, img, lab, EGG_MAP, "egg")

    # flies -- keep Roboflow's own splits; subsample only train
    for split, pairs in flies.items():
        for img, lab in pairs:
            if split == "train" and source_key(img.name) not in keep_fly:
                continue
            emit(split, img, lab, FLY_MAP, "fly")

    # ---------------- data.yaml -------------------------------------------
    names = "\n".join(f"  {i}: {c}" for i, c in enumerate(CLASSES))
    (out / "data.yaml").write_text(
        f"path: {out}\ntrain: train/images\nval: valid/images\ntest: test/images\n\n"
        f"nc: {len(CLASSES)}\nnames:\n{names}\n")

    # ---------------- verify ----------------------------------------------
    print("\n" + "=" * 66)
    print(f"{'split':<8}{'images':>9}" + "".join(f"{c.split()[0][:9]:>11}" for c in CLASSES))
    print("-" * 66)
    for s in SPLITS:
        row = f"{s:<8}{files[s]:>9}"
        for i in range(len(CLASSES)):
            row += f"{stats[s][i]:>11}"
        print(row)
    print("=" * 66)

    problems = []
    # leakage check: no source key may appear in more than one split
    where: dict[str, set[str]] = defaultdict(set)
    for s in SPLITS:
        for lab in (out / s / "labels").iterdir():
            where[source_key(lab.stem)].add(s)
    leaked = [k for k, v in where.items() if len(v) > 1]
    if leaked:
        problems.append(f"LEAKAGE: {len(leaked)} source images span splits "
                        f"(e.g. {leaked[:3]})")
    else:
        print("✓ no source image appears in more than one split")

    for s in SPLITS:
        if files[s] == 0:
            problems.append(f"{s} split is EMPTY")
    for i, c in enumerate(CLASSES):
        if stats["valid"][i] == 0:
            problems.append(f"class {i} ({c}) has NO validation instances "
                            f"-- you'd be blind to it")
    if empty:
        print(f"note: {empty} label files are empty (background images)")

    if problems:
        print("\n!! PROBLEMS")
        for p in problems:
            print(f"   - {p}")
    else:
        print("✓ every class has validation instances")
        print("✓ all splits populated")

    if tmp is not None and not args.keep_temp:
        shutil.rmtree(tmp, ignore_errors=True)

    print(f"\ndataset -> {out}")
    print(f"data.yaml -> {out / 'data.yaml'}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
