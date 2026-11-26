"""Merge several YOLO datasets into one clean training set.

    python scripts/prepare_dataset.py --src datasets/worker datasets/bulldozer datasets/ppe

What it does, and why:
1. ONE CLASS LIST. Datasets name things differently ("human", "worker", "Person"). Every
   source class is mapped onto: person, excavator, bulldozer, forklift, other_machine.
   Classes we do not need (helmet, gloves...) are dropped and reported.
2. WHO LABELS WHAT. Writes sources.json: for each source dataset, which of our classes it
   actually labels. A bulldozer dataset usually does not label the workers in its photos,
   so those workers look like "background" to training. scripts/pseudo_label.py uses this
   file to fill exactly those gaps, and scripts/evaluate_model.py uses it to score each
   class only on images where that class is fully labelled.
3. NO LEAKS. Public datasets often share photos. A training photo that is (nearly) the same
   as a validation or test photo would make the accuracy look better than it is, so such
   training photos are removed (difference hash, Hamming distance <= --dup-distance).
4. A TEST SET FOR EVERY SOURCE. A source with no test split (Construction-PPE has only train
   and val) gives half of its val photos to test (--test-from-val), chosen by a fixed hash
   so it is the same every run. Without this, its classes could never be scored.
5. STATS. stats.json and a printed table: images and boxes per class per split.

Understands both layouts: Roboflow (<src>/train/images, <src>/valid/images, <src>/test/images)
and Ultralytics (<src>/images/train, <src>/images/val, <src>/images/test).
"""
from __future__ import annotations

import argparse
import json
import shutil
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

CLASSES = ["person", "excavator", "bulldozer", "forklift", "other_machine"]
NAME_MAP = {
    # people
    "person": "person", "persons": "person", "people": "person", "worker": "person",
    "workers": "person", "human": "person", "humans": "person", "pedestrian": "person",
    "construction worker": "person", "construction-worker": "person", "man": "person",
    # machines
    "excavator": "excavator", "excavators": "excavator", "digger": "excavator", "backhoe": "excavator",
    "bulldozer": "bulldozer", "bulldozers": "bulldozer", "dozer": "bulldozer",
    "forklift": "forklift", "fork lift": "forklift", "fork-lift": "forklift",
    "loader": "other_machine", "wheel loader": "other_machine", "wheel_loader": "other_machine",
    "dump truck": "other_machine", "dump_truck": "other_machine", "truck": "other_machine",
    "crane": "other_machine", "mobile crane": "other_machine", "tower crane": "other_machine",
    "roller": "other_machine", "compactor": "other_machine", "grader": "other_machine",
    "concrete mixer": "other_machine", "mixer truck": "other_machine", "machinery": "other_machine",
    "heavy equipment": "other_machine", "construction machine": "other_machine", "vehicle": "other_machine",
}
NAME_MAP.update({"bull dozer": "bulldozer", "dumb truck": "other_machine", "dump truck": "other_machine",
                 "mobile crane": "other_machine", "backhoe loader": "other_machine",
                 "concrete mixer truck": "other_machine"})
# Tower cranes are fixed and tall: their box is mostly sky, not a ground footprint a worker can walk into.
NAME_MAP.pop("tower crane", None)


def norm(name) -> str:
    """'Bull_dozer', 'bull-dozer' and 'Bull Dozer' all become 'bull dozer'."""
    return " ".join(str(name).lower().replace("_", " ").replace("-", " ").split())


SPLITS = {"train": ["train"], "val": ["val", "valid", "validation"], "test": ["test"]}
IMAGES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def class_names(src: Path) -> dict[int, str]:
    yml = next(iter(sorted(src.glob("*.yaml"))), None)
    if yml is None:
        raise SystemExit(f"No data.yaml in {src}")
    names = yaml.safe_load(yml.read_text())["names"]
    return {int(k): v for k, v in names.items()} if isinstance(names, dict) else dict(enumerate(names))


def split_dirs(src: Path, aliases: list[str]):
    for a in aliases:
        for img, lbl in ((src / a / "images", src / a / "labels"), (src / "images" / a, src / "labels" / a)):
            if img.is_dir():
                return img, lbl
    return None


def dhash(path: Path) -> int | None:
    """64-bit difference hash: survives resizing and re-compression, not real edits."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    small = cv2.resize(img, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int(np.packbits(bits).view(">u8")[0])


def hamming_min(h: int, pool: np.ndarray) -> int:
    if pool.size == 0:
        return 64
    x = np.bitwise_xor(pool, np.uint64(h))
    return int(np.unpackbits(x.view(np.uint8)).reshape(-1, 64).sum(axis=1).min())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", nargs="+", required=True, type=Path)
    ap.add_argument("--out", default="data/merged", type=Path)
    ap.add_argument("--dup-distance", type=int, default=4, help="max Hamming distance counted as the same photo")
    ap.add_argument("--keep-empty", action="store_true", help="keep images left with no boxes (as background)")
    ap.add_argument("--test-from-val", type=float, default=0.5,
                    help="share of val photos moved to test for a source that has no test split")
    args = ap.parse_args()
    if args.out.exists():
        shutil.rmtree(args.out)

    sources, kept, dropped = {}, Counter(), Counter()
    per_split = defaultdict(Counter)
    items = []                                         # (split, src, img_path, lines)
    for src in args.src:
        names = class_names(src)
        remap = {i: CLASSES.index(NAME_MAP[norm(n)]) for i, n in names.items() if norm(n) in NAME_MAP}
        labelled = sorted({CLASSES[j] for j in remap.values()}, key=CLASSES.index)
        sources[src.name] = {"path": str(src), "original_classes": list(names.values()),
                             "labels_classes": labelled, "images": {}}
        print(f"{src.name}: {list(names.values())}")
        print(f"  mapped: {[f'{names[i]} -> {CLASSES[j]}' for i, j in remap.items()] or 'NOTHING (check names)'}")
        has_test = split_dirs(src, SPLITS["test"]) is not None
        for split, aliases in SPLITS.items():
            found = split_dirs(src, aliases)
            if not found:
                continue
            img_dir, lbl_dir = found
            for img in sorted(img_dir.iterdir()):
                if img.suffix.lower() not in IMAGES:
                    continue
                lbl, lines = lbl_dir / f"{img.stem}.txt", []
                if lbl.exists():
                    for line in lbl.read_text().splitlines():
                        parts = line.split()
                        if len(parts) < 5:
                            continue
                        cls = int(float(parts[0]))
                        if cls in remap:
                            if len(parts) > 5:          # a polygon: turn it into its bounding box
                                xs, ys = [float(v) for v in parts[1::2]], [float(v) for v in parts[2::2]]
                                box = [(min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, max(xs) - min(xs), max(ys) - min(ys)]
                                parts = [parts[0]] + [f"{v:.6f}" for v in box]
                            lines.append(" ".join([str(remap[cls]), *parts[1:5]]))
                        else:
                            dropped[names.get(cls, f"class {cls}")] += 1
                if lines or args.keep_empty:
                    target = split
                    if split == "val" and not has_test and zlib.crc32(img.stem.encode()) % 1000 < args.test_from_val * 1000:
                        target = "test"
                    items.append((target, src.name, img, lines))

    # ---- leak removal: drop training photos that also appear in val/test ----
    held_out = [dhash(img) for split, _, img, _ in items if split != "train"]
    pool = np.array([h for h in held_out if h is not None], dtype=np.uint64)
    leaks = Counter()
    clean = []
    for it in items:
        if it[0] == "train":
            h = dhash(it[2])
            if h is not None and hamming_min(h, pool) <= args.dup_distance:
                leaks[it[1]] += 1
                continue
        clean.append(it)

    for split, src_name, img, lines in clean:
        out_img, out_lbl = args.out / split / "images", args.out / split / "labels"
        out_img.mkdir(parents=True, exist_ok=True)
        out_lbl.mkdir(parents=True, exist_ok=True)
        stem = f"{src_name}__{img.stem}"
        shutil.copy2(img, out_img / f"{stem}{img.suffix.lower()}")
        (out_lbl / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        sources[src_name]["images"][split] = sources[src_name]["images"].get(split, 0) + 1
        per_split[split]["images"] += 1
        for line in lines:
            c = CLASSES[int(line.split()[0])]
            per_split[split][c] += 1
            kept[c] += 1

    data = {"path": str(args.out.resolve()), "train": "train/images", "val": "val/images",
            "names": dict(enumerate(CLASSES))}
    if (args.out / "test").exists():
        data["test"] = "test/images"
    (args.out / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    (args.out / "sources.json").write_text(json.dumps(sources, indent=2))
    stats = {"per_split": {k: dict(v) for k, v in per_split.items()}, "dropped_boxes": dict(dropped),
             "leaked_train_images_removed": dict(leaks), "classes": CLASSES}
    (args.out / "stats.json").write_text(json.dumps(stats, indent=2))

    print(f"\n{'split':<6} {'images':>7} " + " ".join(f"{c:>13}" for c in CLASSES))
    for split in ("train", "val", "test"):
        if split in per_split:
            s = per_split[split]
            print(f"{split:<6} {s['images']:>7} " + " ".join(f"{s[c]:>13}" for c in CLASSES))
    print(f"\nDropped boxes (classes we do not use): {dict(dropped)}")
    print(f"Training photos removed because they also appear in val/test: {sum(leaks.values())} {dict(leaks)}")
    missing = [c for c in CLASSES if kept[c] == 0]
    if missing:
        print(f"No boxes at all for: {missing} (fine if no source has them)")
    print(f"Wrote {args.out / 'data.yaml'} and sources.json")


if __name__ == "__main__":
    main()
