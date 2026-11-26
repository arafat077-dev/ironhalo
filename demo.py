"""One command to start everything and play the demo.

    python demo.py                          # broker + services + dashboard + scenarios
    python demo.py --source videos/a.mp4    # a real video through YOLO instead
    python demo.py --scenarios approach retreat

The dashboard opens in your browser and stays up afterwards (approve requests there).
Ctrl+C stops everything.
"""
import argparse
import shutil
import socket
import subprocess
import sys
import time

PY = sys.executable
DEFAULT = ["approach", "caution_pass", "two_workers", "stand_near", "retreat"]


def port_open(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def wait_port(port: int, timeout: float) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        if port_open(port):
            return True
        time.sleep(0.3)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", nargs="+", default=DEFAULT)
    ap.add_argument("--source", help="play this video through YOLO instead of the scenarios")
    ap.add_argument("--calibration", help="calibration YAML for the video")
    ap.add_argument("--pause", type=float, default=4.0, help="seconds between scenarios")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--keep", action="store_true", help="keep the previous database")
    args = ap.parse_args()

    if not args.keep:
        shutil.rmtree("data", ignore_errors=True)
    procs = []
    try:
        if port_open(1883):
            print("An MQTT broker is already running on port 1883: using it.")
        else:
            procs.append(subprocess.Popen([PY, "broker.py"]))
            if not wait_port(1883, 20):
                raise SystemExit("The MQTT broker did not start.")
        procs.append(subprocess.Popen([PY, "services.py"]))
        time.sleep(3)
        procs.append(subprocess.Popen([PY, "-m", "streamlit", "run", "dashboard.py", "--server.port", "8501",
                                       "--server.headless", "true" if args.no_browser else "false"]))
        wait_port(8501, 40)
        print("\nDashboard: http://localhost:8501\n")
        time.sleep(4)
        if args.source:
            cmd = [PY, "run.py", "--source", args.source, "--mqtt", "--realtime", "--live"]
            if args.calibration:
                cmd += ["--calibration", args.calibration]
            subprocess.run(cmd)
        else:
            for sc in args.scenarios:
                subprocess.run([PY, "run.py", "--scenario", sc, "--mqtt", "--realtime", "--live", "--no-video"])
                time.sleep(args.pause)
        print("\nDone playing. The dashboard stays up: approve the resume request there. Ctrl+C to stop.")
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        for p in procs:
            p.terminate()


if __name__ == "__main__":
    main()
