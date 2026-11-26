# How IronHalo works, step by step

Read this before presenting. Each step says what happens, which file does it, and why we built it that way.
Questions the professor is likely to ask, with short answers, are at the end.

## The idea in one paragraph

A camera watches a construction site. Every frame, a YOLO model finds workers and machines. We turn their
positions into metres on the ground, measure how fast each worker is approaching each machine, and predict where
they are walking. Fixed rules react instantly (warn, stop the machine). An AI agent then looks at the same event,
decides what else to do, and explains why. Everything travels over MQTT, is stored in SQLite, and shows on a
dashboard where a human supervisor has the final say on restarting a stopped machine.

## Step 1. See: detection and tracking (`ironhalo/detector.py`)

- **YOLO** looks at one frame and draws boxes around every person and machine, with a class and a confidence.
- **ByteTrack** links boxes across frames, so the same worker keeps the same ID ("worker 3") as they walk.
  Without IDs we could not measure anyone's speed.
- We fine-tune YOLO on construction photos (Step 9). The stock model knows "person" but calls an excavator a
  "truck", so `configs/settings.yaml` maps class names to two roles: *person* and *machine*.
- On the laptop the model runs in **OpenVINO** format, 2 to 3.7 times faster than PyTorch on an Intel CPU.
- **Track memory** (`ironhalo/memory.py`): if the detector loses an object for a moment (dust, a worker behind the
  bucket, an excavator seen from behind), its last box is kept for 5 s (machines) or 1 s (people), drawn thin and
  labelled "(held)". Missing a machine for a second is far more likely than a 20-tonne machine vanishing, so
  keeping it is the safe mistake. On our dusty real clip this turned five on/off alarms into one steady STOP.

## Step 2. Measure: pixels to metres (`ironhalo/geometry.py`)

A camera image is flat; collisions happen on the ground. Two ways to bridge that:

- **Person-height ruler (default).** A worker is about 1.7 m tall. If their box is 68 px tall, then 40 px = 1 m
  at the spot where they stand. We use that scale to convert the gap between the worker and the machine.
  This errs on the safe side: depth looks squashed in an image, so distances towards or away from the camera come
  out shorter than reality, never longer.
- **Calibration (accurate).** Click four points on the ground whose real positions you know
  (`scripts/calibrate.py`). That gives a *homography*: a 3x3 matrix mapping any ground point in the image to metres.

The worker's position is their **foot point** (bottom-centre of the box). The machine's footprint is the **bottom
edge of its box**, where its tracks touch the ground. Distance = shortest distance from the foot to that edge.

## Step 3. Judge the motion (`ironhalo/risk.py`)

For every worker-machine pair, every frame:

- **Distance** (Step 2).
- **Closing speed**: how fast the distance shrinks, measured as the slope of a straight line fitted to the last
  1 second of distances (least squares). One noisy frame cannot fake a high speed.
- **Time-to-collision (TTC)** = distance ÷ closing speed, only while the worker is actually approaching.
  A worker 7.5 m away running at 2.5 m/s has TTC 3 s: more urgent than someone standing still at 4 m.
- **Predicted closest distance**: we also fit the worker's direction of travel and ask "if they keep walking this
  way for 5 seconds, how close will they get?" Someone walking along the machine 8 m away gets 8 m; someone
  heading at it gets 0 m. The agent uses this to tell *passing by* from *heading in*.

Then each pair gets a level: CRITICAL (within 2 m or TTC under 1.5 s), DANGER (within 5 m or TTC under 3 s),
CAUTION (within 10 m), otherwise SAFE.

## Step 4. React fast: the rules (`ironhalo/rules.py`, `ironhalo/pipeline.py`)

- The overall level is the worst pair's level. When it reaches CRITICAL, a **STOP command goes straight to the
  machine**, in about a millisecond. No AI is involved.
- **Hysteresis**: the level goes up immediately but only comes down after 15 calm frames (0.5 s). Otherwise a worker
  standing right at 5.0 m would switch the alarm on and off many times a second.
- An **event** is published only when the level changes, not every frame. That keeps the message stream small.

Why not let the AI stop the machine? An LLM takes one to several seconds to answer. A worker at 2 m/s covers
several metres in that time. Safety-critical reflexes must be fast, simple and predictable; the AI adds judgement
on top. We call this the **two-speed design**.

## Step 5. Communicate: MQTT (`ironhalo/bus.py`, `broker.py`)

MQTT is the standard IoT messaging protocol: devices **publish** messages to named **topics** through a **broker**,
and anyone **subscribed** to a topic receives them. Nobody calls anyone directly, so parts can be added, removed or
restarted independently, exactly like sensors and machines on a real site.

| Topic | From → to | What |
|---|---|---|
| `ironhalo/telemetry` | camera → agent, store | distances and speeds, every 3rd frame |
| `ironhalo/events` | camera → agent, store | a risk level changed |
| `ironhalo/commands` | rules, agent, supervisor → machine | STOP, SLOW, RESUME |
| `ironhalo/alerts` | agent → people | messages to operator, worker, supervisor |
| `ironhalo/approvals/...` | agent ⇄ dashboard | "may the machine restart?" / approve, deny |
| `ironhalo/machine/state` | machine → everyone | RUNNING, SLOWED, STOPPED (retained: new subscribers get the latest at once) |

We use QoS 1 (each message delivered at least once). `broker.py` is a broker written in Python (amqtt), so nothing
extra needs installing; Mosquitto works too. Every message carries its send time, so the machine logs the
**end-to-end latency** of every command (about 1–2 ms on one computer).

## Step 6. Think: the agent (`ironhalo/agent.py`, `ironhalo/tools.py`, `ironhalo/services.py`)

On every event, the agent service hands the event to the agent. The agent is **Gemini with function calling**: we
give it six Python functions as tools, and it decides which to call, reads the answers, and decides what to do.

| Tool | Kind | What it does |
|---|---|---|
| `get_track_history` | look | a worker's recent distances, trend (approaching / receding / steady), predicted closest |
| `get_zone_state` | look | machine state, every worker's distance, how many are in each zone |
| `send_alert` | act | message to operator, worker or supervisor |
| `request_slowdown` | act | machine to reduced speed |
| `create_incident_report` | act | write the safety log entry |
| `request_resume` | act | restart a slowed machine, or ask a human to approve restarting a stopped one |

The system prompt tells it the policy: investigate first; a worker is "heading in" only if they are approaching
*and* their predicted closest distance is inside the danger zone; doing nothing is a valid decision; never alert
"just in case". It ends with a one- or two-sentence explanation, which goes into the **decision log** with every tool
call it made.

**What makes it agentic, not just a chatbot:** it observes (tools that look), decides, and acts on the world (tools
that act), in a loop, on its own, for each event.

**Guardrails are in the code, not in the prompt** (`tools.py`). Even if the model is wrong or tricked, it cannot:
stop or un-stop the machine itself; restart a stopped machine without a human; restart anything while a worker is
within 10 m; slow down a stopped machine; spam the same alert within 2 seconds; or pass invalid arguments.

**Triage**: when the risk is back to SAFE and the machine is running there is nothing to decide, so Gemini is not
called; the log shows `triage`. This saves calls and free-tier quota.

**Backup models**: free-tier keys have small per-model rate limits. On a rate limit (HTTP 429) the agent moves to the
next model in `agent.fallback_models` and rests the limited one for as long as Google asks.

**If Gemini fails** (no internet, quota, timeout), an **offline policy** with the same tools and the same rules
decides instead, and the log marks the decision `offline-fallback`. Without an API key the offline policy runs for
everything. It also makes tests and evaluation repeatable. `python scripts/check_gemini.py` tests your key and picks
a model that works.

The agent runs in its own thread, so a slow answer never blocks MQTT messages.

## Step 7. Act: the machine and the human (`ironhalo/services.py`, `dashboard.py`)

- The **simulated machine** obeys STOP, SLOW and RESUME. A SLOW can never weaken a STOP.
- After a stop, when everyone is clear, the agent calls `request_resume`. It cannot restart the machine itself: an
  **approval card** appears on the dashboard. When the supervisor clicks Approve, the service checks again that no
  worker has come back within 10 m, and only then sends RESUME. This is called **human-in-the-loop**.

## Step 8. Show and remember: dashboard and store (`dashboard.py`, `ironhalo/store.py`)

SQLite stores every event, distance sample, decision (with tool calls and reasoning), alert, command (with latency),
incident report and approval. The Streamlit dashboard reads it every second and shows: the live annotated video, a
coloured risk banner, nearest distance, time-to-collision, predicted closest, which brain decided, alerts, the
approval card, the decision log, a distance-over-time chart, and incident reports.

## Step 9. Learn: training the detector (`notebooks/train_colab.ipynb`, `scripts/`)

- **Transfer learning**: start from YOLO26-small trained on COCO (80 everyday classes) and keep training on
  construction photos. Much less data and time than training from scratch: 1.9 hours on a Colab L4 GPU.
- **Five open datasets merged** (`prepare_dataset.py`): construction workers, bulldozers, workers with
  excavators (overhead CCTV), ACID (machines seen from the ground), and Construction-PPE. Their class names ("human", "worker", "Person") are mapped onto five
  classes: person, excavator, bulldozer, forklift, other_machine.
- **No leaks**: public datasets share photos. A training photo that is (nearly) the same as a test photo would
  inflate the score, so those are removed, found with an image fingerprint (difference hash).
- **Missing labels filled** (`pseudo_label.py`): a bulldozer dataset does not box the workers standing next to
  its machines, which would teach the model that people near machines are background, the worst possible lesson
  for a safety system. A large COCO model boxes those people, and a quickly trained teacher boxes machines in
  worker photos. Only confident boxes, only for classes that dataset never labels, and only in train and
  validation: **test photos are never touched**.
- **Fair scoring** (`evaluate_model.py`): each class is scored only on test photos from datasets that fully
  label it, and person detection is compared with the untrained COCO model (before vs after).
- **mAP50** = average precision when a predicted box counts as correct if it overlaps the true box by at least
  50%. **Recall** = share of real objects found; for safety, person recall matters most.
- **Result** (`models/report/model_report.md`): test mAP50 0.834 overall; person 0.649 (untrained COCO model:
  0.549), excavator 0.885, bulldozer 0.97, forklift 0.761, other_machine 0.935.
- **Why two rounds**: round 1 found excavators in 0% of frames of a ground-level video, because all its excavators
  were seen from overhead CCTV. Round 2 added ACID, and the same clip went to 44%.

## Step 10. Prove it: tests and evaluation (`tests/`, `evaluate.py`)

Six scripted scenarios with known geometry run through the **whole system** (same code as the live demo, with an
in-memory bus). For each we check the risk levels, whether the machine was stopped, and every agent decision.
Result: 6/6 pass, 0 missed stops, 0 false stops, warning 2.8 s before contact in `approach`. 47 automated tests
also cover the geometry, the rules, track memory, every guardrail, the human approval, and the Gemini adapter
(with a fake client), including rate limits and triage.

---

## Questions the professor may ask

**Where is the IoT?**
The parts are independent devices that only talk through an MQTT broker using publish/subscribe topics: the camera
node, the machine, the agent, the dashboard. We measure command latency over MQTT. The camera and machine are
simulated because we have no hardware budget, but swapping in a real camera or a real machine controller only
means publishing and subscribing to the same topics.

**Why not let the AI decide everything?**
Speed and reliability. An LLM answer takes seconds and can be wrong; a stop must come in milliseconds and always.
So the rules handle the reflex and the AI handles judgement. That is the two-speed design.

**What is "agentic" here?**
The model is not only answering text. It chooses tools to gather information, decides, and takes actions that
change the system (alerts, slowdown, reports, resume requests), for every event, without a person prompting it.
Every decision and tool call is logged with a reason.

**Show me a case where the agent correctly does nothing.**
`caution_pass`: a worker walks along the machine 8 m away. The distance is shrinking, but the predicted closest
distance is 8 m, so the agent stays silent and says why. `two_workers` shows it ignoring that worker while acting on
the one running at the machine.

**What if Gemini is down or gives a wrong answer?**
The stop does not depend on it. If the call fails, the offline policy decides and the log says `offline-fallback`.
If the answer is wrong, the guardrails in the tool code still apply: it cannot restart a stopped machine without a
human, or while anyone is within 10 m.

**How accurate is the distance?**
Without calibration it is an estimate from the worker's height, and it errs on the short side, which is the safe
direction. With `scripts/calibrate.py` (four known ground points → homography) it is accurate on the ground plane.
We say this openly in the limitations.

**What is time-to-collision and why use it?**
Distance divided by closing speed. A worker running from 7.5 m is more urgent than one standing at 4 m. In
`approach`, TTC raised the warning at 7.5 m, before the 5 m distance rule would have.

**Why hysteresis?**
So the alarm does not flicker when someone stands on a boundary. The level rises instantly and falls only after
half a second of calm.

**Why MQTT and not HTTP?**
MQTT is lightweight, built for many small devices, and push-based: a STOP reaches the machine as soon as it is
published, without polling. Publish/subscribe also means the camera does not need to know who is listening.

**How did you train the model, and how do you know it is good?**
We fine-tuned YOLO26-small on five open construction datasets merged into one, removed 1,741 photos duplicated
between training and test, filled in labels the datasets were missing with a teacher model, and scored each class
only on test photos where it is fully labelled: mAP50 0.834 overall, person 0.649 against 0.549 for the untrained
model.

**How did you test without a real site?**
Scripted scenarios with exactly known positions run through the full system, plus 47 automated tests. Real video
clips through the trained YOLO model show the perception part. Detector accuracy is the mAP from training.

**What happens when the detector misses the machine?**
Track memory keeps its last position for 5 seconds, so the stop is not cancelled by one bad frame. On our dusty real
clip the excavator was missed when it faced away from the camera, a view rare in the training data; the memory
bridged those gaps and the system held one steady STOP. Adding photos of machines from behind is the real fix.

**What would you do next?**
Calibrate each camera; model the machine's arm reach and rotation; several cameras covering blind spots; a real
machine controller on the commands topic; alerts to a phone or wearable; test with real site footage.

**What did AI tools help with?**
State this honestly in your AI-use statement, and make sure both of you can explain every file. This document is a
good place to start.
