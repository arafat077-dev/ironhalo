"""Measure the trained detector honestly and write the report for the course.

    python scripts/evaluate_model.py --model runs/ironhalo/weights/best.pt --data data/merged \
        --baseline yolo26s.pt --train-dir runs/ironhalo --out reports/model

Fair scoring: each class is scored only on test photos from datasets that fully label
that class (sources.json). Otherwise a correctly found worker in a bulldozer photo that
nobody boxed would count as a mistake. The test split was never pseudo-labelled.

Writes to --out:
  model_report.md     the tables for the report (per-class precision, recall, mAP50, mAP50-95,
                      before/after vs the untrained COCO model, speed, dataset sizes)
  metrics.json        the same numbers, machine-readable
  *.png / *.jpg       confusion matrix, precision-recall curve, training curves, sample predictions
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import yaml


def subset_yaml(data: Path, images: list[Path], names: dict, out: Path, tag: str) -> Path:
    lst = out / f"_list_{tag}.txt"
    lst.write_text("\n".join(str(p.resolve()) for p in images) + "\n")
    y = out / f"_data_{tag}.yaml"
    y.write_text(yaml.safe_dump({"path": str(data.resolve()), "train": str(lst.resolve()),
                                 "val": str(lst.resolve()), "names": names}, sort_keys=False))
    return y


def val(model, yaml_path: Path, imgsz: int, device, classes=None, plots=False, name="val"):
    return model.val(data=str(yaml_path), split="val", imgsz=imgsz, device=device, classes=classes,
                     plots=plots, verbose=False, project=str(yaml_path.parent / "_runs"), name=name, exist_ok=True)


def class_row(m, ci: int) -> dict | None:
    idx = list(m.box.ap_class_index)
    if ci not in idx:
        return None
    k = idx.index(ci)
    p, r, ap50, ap = m.box.class_result(k)
    return {"precision": round(float(p), 3), "recall": round(float(r), 3),
            "mAP50": round(float(ap50), 3), "mAP50_95": round(float(ap), 3)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default="data/merged", type=Path)
    ap.add_argument("--split", default="test", help="test (default) or val if there is no test split")
    ap.add_argument("--baseline", default=None, help="untrained COCO model for the before/after row, e.g. yolo26s.pt")
    ap.add_argument("--train-dir", default=None, help="training run folder, to copy its curves")
    ap.add_argument("--out", default="reports/model", type=Path)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    from ultralytics import YOLO

    args.out.mkdir(parents=True, exist_ok=True)
    names = yaml.safe_load((args.data / "data.yaml").read_text())["names"]
    names = {int(k): v for k, v in names.items()}
    sources = json.loads((args.data / "sources.json").read_text())
    stats = json.loads((args.data / "stats.json").read_text())
    split_dir = args.data / args.split / "images"
    if not split_dir.is_dir():
        raise SystemExit(f"No {args.split} split in {args.data}; use --split val")
    images = sorted(p for p in split_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"})
    model = YOLO(args.model)
    report = {"model": args.model, "split": args.split, "imgsz": args.imgsz, "classes": {}, "baseline": {},
              "dataset": stats, "sources": {k: {"labels_classes": v["labels_classes"], "images": v["images"]}
                                            for k, v in sources.items()}}

    # ---- per class, on fully-labelled photos only ----
    for ci, cname in names.items():
        imgs = [p for p in images if cname in sources.get(p.stem.split("__", 1)[0], {}).get("labels_classes", [])]
        if not imgs:
            continue
        y = subset_yaml(args.data, imgs, names, args.out, cname)
        row = class_row(val(model, y, args.imgsz, args.device, name=f"class_{cname}"), ci)
        if row:
            row["test_images"] = len(imgs)
            report["classes"][cname] = row
        if args.baseline and cname == "person":
            base = YOLO(args.baseline)               # COCO: class 0 is person, as in ours
            if base.names.get(0) == "person":
                brow = class_row(val(base, y, args.imgsz, args.device, classes=[0], name="baseline_person"), 0)
                report["baseline"]["person"] = brow
        Path(y).unlink(missing_ok=True)

    # ---- all classes on the whole split (pessimistic where labels are missing), with plots ----
    y_all = subset_yaml(args.data, images, names, args.out, "all")
    m_all = val(model, y_all, args.imgsz, args.device, plots=True, name="all")
    report["overall"] = {"mAP50": round(float(m_all.box.map50), 3), "mAP50_95": round(float(m_all.box.map), 3),
                         "precision": round(float(m_all.box.mp), 3), "recall": round(float(m_all.box.mr), 3)}
    for f in ("confusion_matrix_normalized.png", "confusion_matrix.png", "BoxPR_curve.png", "PR_curve.png"):
        src = Path(m_all.save_dir) / f
        if src.exists():
            shutil.copy2(src, args.out / f)
    if args.train_dir:
        for f in ("results.png", "labels.jpg", "results.csv"):
            src = Path(args.train_dir) / f
            if src.exists():
                shutil.copy2(src, args.out / f"train_{f}")

    # ---- speed: one image at a time, as the live system runs ----
    sample = images[: min(40, len(images))]
    model.predict(str(sample[0]), imgsz=args.imgsz, device=args.device, verbose=False)   # warm-up
    t0 = time.perf_counter()
    for p in sample:
        model.predict(str(p), imgsz=args.imgsz, device=args.device, verbose=False)
    ms = (time.perf_counter() - t0) * 1000 / len(sample)
    import torch
    report["speed"] = {"ms_per_image": round(ms, 1), "fps": round(1000 / ms, 1),
                       "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() and args.device != "cpu" else "CPU"}

    # ---- sample predictions, 2x3 grid ----
    picks = [images[int(i)] for i in np.linspace(0, len(images) - 1, min(6, len(images)))]
    tiles = [cv2.resize(r.plot(), (480, 360)) for r in model.predict([str(p) for p in picks], imgsz=args.imgsz,
                                                                     device=args.device, verbose=False, conf=0.35)]
    while len(tiles) % 3:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)])
    cv2.imwrite(str(args.out / "sample_predictions.jpg"), grid)
    for f in args.out.glob("_*"):
        shutil.rmtree(f) if f.is_dir() else f.unlink()

    (args.out / "metrics.json").write_text(json.dumps(report, indent=2))
    (args.out / "model_report.md").write_text(markdown(report))
    print(markdown(report))


def markdown(r: dict) -> str:
    L = ["# Detector evaluation", "",
         f"Model `{Path(r['model']).name}`, image size {r['imgsz']}, scored on the **{r['split']}** split, "
         "which was never used for training or pseudo-labelling.", "",
         "## Per class", "",
         "Each class is scored only on test photos from datasets that fully label it.", "",
         "| Class | Test photos | Precision | Recall | mAP50 | mAP50-95 |", "|---|---|---|---|---|---|"]
    for c, v in r["classes"].items():
        L.append(f"| {c} | {v['test_images']} | {v['precision']} | {v['recall']} | **{v['mAP50']}** | {v['mAP50_95']} |")
    o = r["overall"]
    L += ["", f"All classes on all {r['split']} photos: mAP50 **{o['mAP50']}**, mAP50-95 {o['mAP50_95']}, "
          f"precision {o['precision']}, recall {o['recall']} (pessimistic: some objects in some photos are unlabelled).", ""]
    if r["baseline"].get("person") and "person" in r["classes"]:
        b, a = r["baseline"]["person"], r["classes"]["person"]
        L += ["## Before and after training", "",
              "| Model | Person mAP50 | Person recall | Finds excavators / bulldozers / forklifts? |",
              "|---|---|---|---|",
              f"| Untrained COCO model | {b['mAP50']} | {b['recall']} | no (not in its 80 classes) |",
              f"| **IronHalo model** | **{a['mAP50']}** | **{a['recall']}** | yes |", ""]
    s = r["speed"]
    L += ["## Speed", "", f"{s['ms_per_image']} ms per image ({s['fps']} frames per second) on {s['device']}, "
          "one image at a time as in the live system.", "", "## Training data", "",
          "| Source dataset | Labels | Train | Val | Test |", "|---|---|---|---|---|"]
    for k, v in r["sources"].items():
        im = v["images"]
        L.append(f"| {k} | {', '.join(v['labels_classes'])} | {im.get('train', 0)} | {im.get('val', 0)} | {im.get('test', 0)} |")
    leaks = sum(r["dataset"].get("leaked_train_images_removed", {}).values())
    L += ["", f"{leaks} training photos were removed because they also appeared in validation or test.",
          "", "Figures: `confusion_matrix_normalized.png`, `BoxPR_curve.png`, `train_results.png`, `sample_predictions.jpg`."]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
