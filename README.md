<div align="center">

# IronHalo

**Agentic AIoT machinery collision prevention for construction sites**

A camera finds workers and heavy machines, fixed rules stop the machine before contact,
and a Gemini agent warns people, files the report and asks a human before the machine restarts.

[![CI](https://github.com/arafat077-dev/ironhalo/actions/workflows/ci.yml/badge.svg)](https://github.com/arafat077-dev/ironhalo/actions/workflows/ci.yml)
[![Python 3.11](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![YOLO26](https://img.shields.io/badge/detector-YOLO26s-111F68)](https://docs.ultralytics.com/)
[![Gemini](https://img.shields.io/badge/agent-Gemini-4285F4?logo=googlegemini&logoColor=white)](https://ai.google.dev/)
[![MQTT](https://img.shields.io/badge/IoT-MQTT-660066?logo=mqtt&logoColor=white)](https://mqtt.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arafat077-dev/ironhalo/blob/main/notebooks/train_colab.ipynb)

<img src="assets/dashboard_gemini_stop.png" width="720" alt="IronHalo dashboard: CRITICAL, machine stopped, Gemini decision log with tool calls">

*Real site video: the rules stopped the machine at once; Gemini then investigated with its tools, alerted the
operator and the worker, and filed an incident report.*

</div>

---

## Contents

[Why](#why) · [How it works](#how-it-works) · [Results](#results) · [Quick start](#quick-start) ·
[Usage](#usage) · [Train the detector](#train-the-detector) · [Project structure](#project-structure) ·
[Limitations](#limitations) · [Team](#team) · [License](#license)

## Why

Workers on foot next to excavators, bulldozers and forklifts are one of construction's deadliest combinations:
about 75% of struck-by fatalities involve heavy equipment
([OSHA](https://www.osha.gov/etools/construction/struck-by)). Operators have blind spots, and a spotter cannot
watch every side of a machine all day. IronHalo watches for them, stops the machine in time, and handles the human
side of the event.

## How it works

<div align="center">
<img src="assets/architecture.png" width="760" alt="Architecture: fast path, IoT layer, slow agentic path">
</div>

**Two speeds.** The stop never waits for the AI.

| | Fast path | Slow path |
|---|---|---|
| Runs | every video frame | on each change of risk level |
| Decides | SAFE / CAUTION / DANGER / CRITICAL, and STOP | who to warn, slow down or not, report, restart request |
| How | fixed, tested rules | Gemini with function calling and 6 tools |
| Time | **~0.2 ms** | **~5–9 s** |

1. **See.** A fine-tuned **YOLO26s** (OpenVINO on CPU) finds people and five kinds of machine; **ByteTrack** keeps
   an ID on each. **Track memory** holds a briefly lost machine for 5 s and a worker for 1 s, so dust or a rear view
   cannot cancel an alarm.
2. **Measure.** Distance from a worker's feet to the machine's ground edge (person-height ruler, or a 4-point
   calibration), closing speed, **time to collision** and the worker's predicted closest approach. The cab operator
   is excluded.
3. **React.** CRITICAL (≤ 2 m or TTC ≤ 1.5 s) publishes **STOP** straight to the machine. Hysteresis stops the
   alarm from flickering at a boundary.
4. **Think.** The agent reads the event, calls `get_track_history` and `get_zone_state`, then acts with
   `send_alert`, `request_slowdown`, `create_incident_report` or `request_resume`, and explains why.
   **Guardrails live in the tool code**: it cannot issue or cancel a stop, and a stopped machine restarts only
   when a supervisor approves on the dashboard.
5. **Stay useful offline.** Triage skips events with nothing to decide, backup models take over on rate limits, and
   an offline policy with the same tools decides if Gemini is unavailable. Every decision is labelled with who made it.

Everything travels over **MQTT** (amqtt broker, QoS 1, retained machine state), is stored in **SQLite**, and shows
on a **Streamlit** dashboard. Full walkthrough: [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md).

## Results

**Detector**, on a held-out test split never used for training
([model report](models/report/model_report.md)):

<div align="center">
<img src="assets/results_map50.png" width="680" alt="mAP50 by class: bulldozer 0.970, other machine 0.935, excavator 0.885, forklift 0.761, person 0.649 (untrained COCO model 0.549)">
</div>

| | mAP50 | Precision | Recall |
|---|---|---|---|
| All classes, 1,122 test photos | **0.834** | 0.907 | 0.785 |
| Person, vs the untrained COCO model | **0.649** vs 0.549 | 0.904 | 0.558 |

**Whole system**, six scripted scenarios through the real code (`python evaluate.py`):
**6/6 passed, 0 missed stops, 0 false stops.** In `approach`, time to collision raised the first warning at 7.5 m,
2.8 s before contact. The agent chose to do nothing on 6 of 15 events, each time with a stated reason.
[Full table](docs/evaluation.md).

**Real site video**, never seen in training:

<div align="center">
<img src="assets/real_video_detections.jpg" width="760" alt="Detections on two real construction videos">
</div>

| Clip | Worker found | Machine found |
|---|---|---|
| Excavator in dust, worker beside it | 100% of frames | 28% tracked, 44% per frame (0% in round 1) |
| Street excavator, groups of people | 89% | 75% |

<div align="center">
<img src="assets/track_memory.jpg" width="760" alt="Track memory: the excavator box is held while the machine faces away">
<br><em>When the excavator turns its back, the detector loses it; track memory holds it (thin box, "held")
and the STOP stays on.</em>
</div>

## Quick start

Requires Python 3.11 (Anaconda recommended on Windows). Five commands:

```bash
conda create -n ironhalo python=3.11 -y
conda activate ironhalo
pip install -r requirements.txt
pytest -q                # 47 tests, no GPU or internet needed
python demo.py           # broker + services + dashboard + 5 scenarios
```

The dashboard opens at http://localhost:8501. After the last scenario, click **Approve** to restart the machine.

**Use the real Gemini agent** (optional; without a key the offline policy decides):

```bash
cp .env.example .env     # then paste your free key from https://aistudio.google.com/apikey
python scripts/check_gemini.py   # tests the key and picks a model your key can use
```

> [!NOTE]
> On Windows 11, **Smart App Control** may block PyTorch's DLLs (`WinError 4551`). Turn it off in
> Windows Security → App & browser control → Smart App Control. Defender antivirus stays on.

## Usage

```bash
python demo.py --source videos/clip.mp4                   # the whole system on a real video
python run.py --source videos/clip.mp4 --show             # detection and risk only, in a window
python run.py --scenario approach                          # one scripted scenario, no detector
python scripts/calibrate.py videos/clip.mp4               # click 4 ground points -> true metres
python demo.py --source videos/clip.mp4 --calibration configs/calibration_clip.yaml
python evaluate.py                                         # score all scenarios -> docs/evaluation.md
```

Every threshold (distances, TTC, hysteresis, memory, model names) lives in
[`configs/settings.yaml`](configs/settings.yaml). Videos are not in the repository; see
[videos/README.md](videos/README.md).

## Train the detector

[`notebooks/train_colab.ipynb`](notebooks/train_colab.ipynb) runs the whole pipeline on Google Colab
(about 2 hours on an L4 GPU):

1. downloads five public datasets (Roboflow: workers, bulldozers, excavators, ACID; plus Construction-PPE),
2. merges them into five classes, removes 1,741 photos duplicated between train and test (dHash), and
   fills missing person labels with a YOLO26x teacher (never on test photos),
3. fine-tunes YOLO26s, evaluates each class fairly against the untrained model, and tests on a real video,
4. exports OpenVINO and downloads the model zip. Unzip it into `models/`.

Your Roboflow key goes in Colab **Secrets** as `ROBOFLOW_API_KEY`, never in a cell.

## Project structure

```text
ironhalo/
├── ironhalo/               # the system, as a package
│   ├── detector.py         #   YOLO + ByteTrack
│   ├── memory.py           #   track memory for briefly lost objects
│   ├── geometry.py         #   pixels to metres, operator-in-cab rule
│   ├── risk.py             #   distance, closing speed, TTC, predicted closest
│   ├── rules.py            #   fast safety rules with hysteresis
│   ├── pipeline.py         #   per-frame fast path, publishes events and STOP
│   ├── agent.py            #   Gemini agent, triage, model fallback, offline policy
│   ├── tools.py            #   the agent's 6 tools and their guardrails
│   ├── services.py         #   machine simulator and agent service
│   ├── bus.py              #   MQTT and in-memory publish/subscribe
│   ├── store.py            #   SQLite storage
│   ├── scenarios.py        #   scripted test scenarios
│   └── harness.py, draw.py, types.py
├── run.py                  # pipeline on a video, webcam or scenario
├── demo.py                 # one command: broker, services, dashboard, playback
├── dashboard.py            # Streamlit user interface
├── broker.py, services.py  # MQTT broker; machine and agent services
├── evaluate.py             # scenario evaluation -> docs/evaluation.md
├── configs/settings.yaml   # every threshold and setting
├── models/                 # trained YOLO26s (PyTorch + OpenVINO) and its report
├── notebooks/              # Colab training notebook
├── scripts/                # dataset prep, pseudo-labels, model evaluation, calibration, Gemini check
├── tests/                  # 47 pytest tests
├── docs/                   # how it works, evaluation results
└── assets/                 # figures for this README
```

## Limitations

- **Small, distant workers** are often missed (person recall 0.558 on the test set, mostly tiny figures in
  overhead CCTV). Normal-size workers in our videos are found in 89–100% of frames.
- **Rear views of excavators** are rare in public data; track memory bridges short gaps, more data is the fix.
- **Distance without calibration** is an estimate from the worker's height; calibrate fixed cameras.
- **Software only**: the camera is a video file and the machine is simulated. A real controller would subscribe to
  the same `ironhalo/commands` topic.

## Team

Team **IronHalo**, IoT course, Sejong University, Fall 2026:
**Mohammad Arafat** and **Mahmud Rakib**.

**AI use.** We used an AI assistant (Claude) to help design, code, debug and document this project, and Gemini is
part of the system itself. We ran every experiment ourselves and can explain every file.

## Acknowledgements

[Ultralytics YOLO](https://github.com/ultralytics/ultralytics) ·
[ByteTrack](https://arxiv.org/abs/2110.06864) ·
[OpenVINO](https://github.com/openvinotoolkit/openvino) ·
[Google Gemini API](https://ai.google.dev/) ·
[amqtt](https://github.com/Yakifo/amqtt) ·
[Streamlit](https://streamlit.io/) ·
datasets from [Roboflow Universe](https://universe.roboflow.com/) and the ACID construction-machine dataset.
Each dataset keeps its own license.

## License

Code under the [MIT License](LICENSE). If you use IronHalo, please cite it with [CITATION.cff](CITATION.cff).
