"""Calibrate a camera so distances on a real video are true metres.

Pick 4 points on the ground in one video frame whose real positions you know or can
estimate (corners of a parking bay, cones, road markings, a truck's length...). Give
their real positions in metres, in any consistent layout. A homography (3x3 matrix) then
maps every ground point in the image to metres.

    python scripts/calibrate.py videos/site.mp4
        click 4 ground points in the window, then type their real positions
    python scripts/calibrate.py videos/site.mp4 --image-points "100,600 900,600 820,380 200,380" \
        --ground-points "0,0 10,0 10,15 0,15"

Saves configs/calibration_<video>.yaml. Use it with:
    python run.py --source videos/site.mp4 --calibration configs/calibration_site.yaml
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ironhalo.geometry import load_calibration  # noqa: E402


def parse_points(text: str) -> list[list[float]]:
    pts = [[float(v) for v in p.split(",")] for p in text.split()]
    if len(pts) != 4 or any(len(p) != 2 for p in pts):
        raise SystemExit("Give exactly 4 points as 'x,y x,y x,y x,y'.")
    return pts


def click_points(frame) -> list[list[float]]:
    pts, shown = [], frame.copy()

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append([float(x), float(y)])
            cv2.circle(shown, (x, y), 6, (0, 200, 255), -1)
            cv2.putText(shown, str(len(pts)), (x + 8, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)

    cv2.namedWindow("calibrate: click 4 ground points, then press any key")
    cv2.setMouseCallback("calibrate: click 4 ground points, then press any key", on_mouse)
    while len(pts) < 4:
        cv2.imshow("calibrate: click 4 ground points, then press any key", shown)
        if cv2.waitKey(20) == 27:
            raise SystemExit("Cancelled.")
    cv2.imshow("calibrate: click 4 ground points, then press any key", shown)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    return pts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--frame", type=int, default=0, help="which frame to use")
    ap.add_argument("--image-points", help="'x,y x,y x,y x,y' instead of clicking")
    ap.add_argument("--ground-points", help="'x,y x,y x,y x,y' in metres instead of typing")
    ap.add_argument("--out")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, args.frame)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"Cannot read frame {args.frame} of {args.video}")

    img = parse_points(args.image_points) if args.image_points else click_points(frame)
    if args.ground_points:
        gnd = parse_points(args.ground_points)
    else:
        print("Real position of each point in metres, as x,y (e.g. 0,0  then 10,0 ...):")
        gnd = [[float(v) for v in input(f"  point {i + 1}: ").split(",")] for i in range(4)]

    out = Path(args.out or f"configs/calibration_{Path(args.video).stem}.yaml")
    out.write_text(yaml.safe_dump({"video": str(args.video), "image_points": img, "ground_points_m": gnd},
                                  sort_keys=False))
    H = load_calibration(out)
    back = cv2.perspectiveTransform(np.float32(img).reshape(-1, 1, 2), H).reshape(-1, 2)
    err = float(np.max(np.abs(back - np.float32(gnd))))
    print(f"Saved {out}  (check: points map back within {err:.3f} m)")
    print(f"Use it:  python run.py --source {args.video} --calibration {out}")


if __name__ == "__main__":
    main()
