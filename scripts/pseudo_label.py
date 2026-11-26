"""Fill in classes that a source dataset never labelled, using a stronger "teacher" model.

    python scripts/pseudo_label.py --data data/merged --teacher yolo26x.pt --map person=person
    python scripts/pseudo_label.py --data data/merged --teacher runs/teacher/weights/best.pt \
        --map excavator=excavator --map bulldozer=bulldozer --map forklift=forklift --map other_machine=other_machine

Why: when datasets are merged, a photo from the bulldozer dataset may show three workers
that nobody boxed. Training then learns "people in front of machines are background",
which is the exact case our safety system cares about most. Pseudo-labelling asks a
teacher model to box those missing objects, but ONLY:
  - for classes that image's source never labels (sources.json), so real labels are never touched;
  - when the teacher is confident (--conf), and the box does not repeat an existing one;
  - in train and val. The test split stays as humans labelled it, so the final score is honest.
Every added box is listed in pseudo_labels.json.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import yaml


def xywhn_to_xyxy(b):
    x, y, w, h = b
    return np.array([x - w / 2, y - h / 2, x + w / 2, y + h / 2])


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/merged", type=Path)
    ap.add_argument("--teacher", required=True, help="model used to find the missing objects")
    ap.add_argument("--map", action="append", required=True,
                    help="teacher_class=our_class, e.g. person=person (repeatable)")
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--splits", nargs="+", default=["train", "val"])
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    from ultralytics import YOLO

    classes = [v for _, v in sorted(yaml.safe_load((args.data / "data.yaml").read_text())["names"].items())]
    sources = json.loads((args.data / "sources.json").read_text())
    teacher = YOLO(args.teacher)
    tnames = {v.lower(): k for k, v in teacher.names.items()}
    mapping = {}                                         # teacher class id -> our class id
    for m in args.map:
        t, o = (s.strip() for s in m.split("=", 1))
        if t.lower() not in tnames:
            raise SystemExit(f"Teacher has no class '{t}'. It has: {list(teacher.names.values())}")
        if o not in classes:
            raise SystemExit(f"'{o}' is not one of our classes {classes}")
        mapping[tnames[t.lower()]] = classes.index(o)

    log = {"teacher": args.teacher, "conf": args.conf, "map": args.map, "added": [], "counts": {}}
    counts = Counter()
    for split in args.splits:
        img_dir = args.data / split / "images"
        if not img_dir.is_dir():
            continue
        todo = []                                         # (image, set of our class ids to fill)
        for img in sorted(img_dir.iterdir()):
            src = img.stem.split("__", 1)[0]
            have = set(sources.get(src, {}).get("labels_classes", []))
            fill = {o for o in mapping.values() if classes[o] not in have}
            if fill:
                todo.append((img, fill))
        print(f"{split}: {len(todo)} images may be missing some of {sorted({classes[o] for o in mapping.values()})}")
        for start in range(0, len(todo), args.batch):
            chunk = todo[start:start + args.batch]
            results = teacher.predict([str(p) for p, _ in chunk], conf=args.conf, imgsz=args.imgsz,
                                      device=args.device, verbose=False)
            for (img, fill), r in zip(chunk, results):
                lbl = args.data / split / "labels" / f"{img.stem}.txt"
                lines = lbl.read_text().splitlines() if lbl.exists() else []
                existing = [(int(ln.split()[0]), xywhn_to_xyxy([float(v) for v in ln.split()[1:5]]))
                            for ln in lines if ln.strip()]
                new = []
                for cls, box, conf in zip(r.boxes.cls.int().tolist(), r.boxes.xywhn.tolist(), r.boxes.conf.tolist()):
                    o = mapping.get(cls)
                    if o is None or o not in fill:
                        continue
                    bx = xywhn_to_xyxy(box)
                    if any(c == o and iou(bx, e) >= 0.5 for c, e in existing):
                        continue
                    existing.append((o, bx))
                    line = f"{o} " + " ".join(f"{v:.6f}" for v in box)
                    new.append(line)
                    log["added"].append({"split": split, "image": img.name, "class": classes[o],
                                         "conf": round(conf, 3)})
                    counts[(split, classes[o])] += 1
                if new:
                    lbl.parent.mkdir(parents=True, exist_ok=True)
                    lbl.write_text("\n".join(lines + new) + "\n")

    log["counts"] = {f"{s}/{c}": n for (s, c), n in sorted(counts.items())}
    out = args.data / "pseudo_labels.json"
    previous = json.loads(out.read_text()) if out.exists() else []
    out.write_text(json.dumps((previous if isinstance(previous, list) else [previous]) + [log], indent=1))
    print("Boxes added:", log["counts"] or "none")
    print(f"Logged in {out}")


if __name__ == "__main__":
    main()
