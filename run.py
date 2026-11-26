"""Run the pipeline on a video, a webcam, or a scripted scenario.

  python run.py --scenario all                          # quick check: no GPU, no broker
  python run.py --source videos/site.mp4 --show         # YOLO on a real video
  python run.py --scenario approach --mqtt --realtime --live
                                                        # feed the live system (demo.py does this)
Options
  --mqtt         publish telemetry, events and commands to the MQTT broker
  --realtime     play at the video's own speed (for a watchable live demo)
  --live         write the latest frame and state to data/live for the dashboard
  --calibration  a YAML from scripts/calibrate.py, for true metre distances on a real video
Each run writes runs/<name>/annotated.mp4, events.jsonl and summary.json.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import yaml

from ironhalo.draw import draw, scenario_background
from ironhalo.geometry import load_calibration
from ironhalo.pipeline import Pipeline
from ironhalo.scenarios import EDGE_Y, FPS as SC_FPS, H, SCENARIOS, W
from ironhalo.types import level_rank


def video_frames(source: str, detector):
    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video source: {source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        yield i, i / fps, frame, detector(frame)
        i += 1
    cap.release()


def scenario_frames(name: str):
    bg = scenario_background(name, W, H, EDGE_Y)
    for i, dets in enumerate(SCENARIOS[name]()):
        yield i, i / SC_FPS, bg.copy(), dets


def play(frames, pipe: Pipeline, out_dir: Path, fps: float, show=False, realtime=False, video=True) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    writer, worst, n_events, t0, n = None, "SAFE", 0, time.perf_counter(), 0
    with open(out_dir / "events.jsonl", "w") as log:
        for i, t, frame, dets in frames:
            risks, ev = pipe.step(i, t, dets)
            if ev:
                n_events += 1
                log.write(json.dumps(ev.to_dict()) + "\n")
                who = (f" worker {ev.person_id}  {ev.distance_m:.1f} m" if ev.distance_m is not None
                       else " (no worker near a machine in view)")
                print(f"  t={t:6.2f}s  {ev.previous:>8} -> {ev.level:<8} rules: {ev.action:<7}{who}"
                      + (f"  TTC {ev.ttc_s:.1f} s" if ev.ttc_s else ""))
            if level_rank(pipe.level) > level_rank(worst):
                worst = pipe.level
            n += 1
            proc_fps = n / (time.perf_counter() - t0)
            frame = draw(frame, pipe.last_dets, risks, pipe.level, proc_fps)
            if i % 2 == 0:
                pipe.write_live(frame, risks, t, i, proc_fps)
            if video:
                if writer is None:
                    writer = cv2.VideoWriter(str(out_dir / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                             fps, (frame.shape[1], frame.shape[0]))
                writer.write(frame)
            if show:
                cv2.imshow("IronHalo (q to quit)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            if realtime:
                wait = t0 + (i + 1) / fps - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
    if writer:
        writer.release()
    if show:
        cv2.destroyAllWindows()
    summary = {"frames": n, "processing_fps": round(n / (time.perf_counter() - t0), 1),
               "events": n_events, "worst_level": worst, "final_level": pipe.level}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--source", help="video file or webcam index (0)")
    src.add_argument("--scenario", choices=[*SCENARIOS, "all"])
    ap.add_argument("--config", default="configs/settings.yaml")
    ap.add_argument("--model", help="override the model in the config")
    ap.add_argument("--calibration", help="calibration YAML from scripts/calibrate.py")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--mqtt", action="store_true")
    ap.add_argument("--realtime", action="store_true")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--no-video", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    bus = None
    if args.mqtt:
        from ironhalo.bus import connect
        bus = connect(cfg, f"camera-{time.time_ns() % 100000}")
    live = cfg["live_dir"] if args.live else None
    H_cal = load_calibration(args.calibration) if args.calibration else None

    if args.scenario:
        for name in (list(SCENARIOS) if args.scenario == "all" else [args.scenario]):
            print(f"\nScenario: {name}")
            pipe = Pipeline(cfg, bus, scenario=name, live_dir=live)
            s = play(scenario_frames(name), pipe, Path("runs") / name, SC_FPS, args.show,
                     args.realtime, not args.no_video)
            print(f"  summary: {s}")
            if bus:
                time.sleep(1.0)          # give the agent time before the next scenario
    else:
        from ironhalo.detector import Detector
        det = Detector(args.model or cfg["model"], cfg["class_roles"], cfg["conf"], cfg["imgsz"], cfg["tracker"])
        cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        cap.release()
        name = "webcam" if args.source.isdigit() else Path(args.source).stem
        print(f"Running {args.source} with {args.model or cfg['model']}"
              f" ({'calibrated' if H_cal is not None else 'person-height ruler'})")
        pipe = Pipeline(cfg, bus, scenario=name, live_dir=live, homography=H_cal)
        s = play(video_frames(args.source, det), pipe, Path("runs") / name, fps, args.show,
                 args.realtime, not args.no_video)
        print(f"summary: {s}\nOutputs in runs/{name}/")
    if bus:
        time.sleep(0.5)
        bus.close()


if __name__ == "__main__":
    main()
