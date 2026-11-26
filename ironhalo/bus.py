"""The message bus: the IoT layer.

Every part of the system talks through publish/subscribe topics instead of calling
each other directly, exactly like IoT devices on a real site:

  ironhalo/telemetry          camera -> everyone   distance samples, every few frames
  ironhalo/events             camera -> agent      a risk level changed
  ironhalo/commands           rules/agent -> machine   STOP / SLOW / RESUME
  ironhalo/alerts             agent -> people      messages to operator / worker / supervisor
  ironhalo/decisions          agent -> dashboard   the agent's decision and reasoning
  ironhalo/approvals/request  agent -> dashboard   "may the machine resume?"
  ironhalo/approvals/response dashboard -> agent   approve / deny
  ironhalo/machine/state      machine -> everyone  RUNNING / SLOWED / STOPPED (retained)
  ironhalo/incidents          agent -> store       incident reports

Two implementations, one interface:
  MqttBus   - real MQTT through a broker (paho-mqtt). Used by the live demo.
  MemoryBus - same API inside one process. Used by tests and evaluation.
publish() stamps every message with `_t` (send time) so receivers can measure latency.
"""
from __future__ import annotations

import json
import threading
import time
from collections import defaultdict
from typing import Callable

Callback = Callable[[str, dict], None]


class Topics:
    def __init__(self, prefix: str = "ironhalo"):
        self.telemetry = f"{prefix}/telemetry"
        self.events = f"{prefix}/events"
        self.commands = f"{prefix}/commands"
        self.alerts = f"{prefix}/alerts"
        self.decisions = f"{prefix}/decisions"
        self.approval_request = f"{prefix}/approvals/request"
        self.approval_response = f"{prefix}/approvals/response"
        self.machine_state = f"{prefix}/machine/state"
        self.incidents = f"{prefix}/incidents"


class MemoryBus:
    def __init__(self):
        self._subs: dict[str, list[Callback]] = defaultdict(list)
        self._retained: dict[str, dict] = {}
        self._lock = threading.Lock()

    def subscribe(self, topic: str, callback: Callback):
        with self._lock:
            self._subs[topic].append(callback)
            retained = self._retained.get(topic)
        if retained is not None:
            callback(topic, retained)

    def publish(self, topic: str, payload: dict, retain: bool = False):
        payload = {**payload, "_t": time.time()}
        with self._lock:
            if retain:
                self._retained[topic] = payload
            subs = list(self._subs.get(topic, []))
        for cb in subs:
            cb(topic, payload)

    def close(self):
        pass


class MqttBus:
    def __init__(self, host: str = "127.0.0.1", port: int = 1883, client_id: str = ""):
        import paho.mqtt.client as mqtt

        self._mqtt = mqtt
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=client_id)
        self.client.on_connect = self._on_connect
        self.client.on_message = self._on_message
        self.host, self.port = host, port
        self._subs: dict[str, list[Callback]] = defaultdict(list)
        self._lock = threading.Lock()

    def start(self, timeout: float = 5.0) -> "MqttBus":
        try:
            self.client.connect(self.host, self.port, keepalive=30)
        except OSError as e:
            raise SystemExit(f"Cannot reach the MQTT broker at {self.host}:{self.port} ({e}).\n"
                             "Start it first:  python broker.py")
        self.client.loop_start()
        t0 = time.time()
        while not self.client.is_connected() and time.time() - t0 < timeout:
            time.sleep(0.02)
        return self

    def _on_connect(self, client, userdata, flags, reason_code, properties=None):
        with self._lock:
            topics = list(self._subs)
        for t in topics:                     # (re)subscribe, also after a reconnect
            client.subscribe(t, qos=1)

    def _on_message(self, client, userdata, msg):
        try:
            payload = json.loads(msg.payload.decode())
        except (ValueError, UnicodeDecodeError):
            return
        with self._lock:
            subs = [cb for pat, cbs in self._subs.items()
                    if self._mqtt.topic_matches_sub(pat, msg.topic) for cb in cbs]
        for cb in subs:
            try:
                cb(msg.topic, payload)
            except Exception as e:          # one bad handler must not stop the network loop
                print(f"[bus] handler error on {msg.topic}: {e!r}")

    def subscribe(self, topic: str, callback: Callback):
        with self._lock:
            first = topic not in self._subs
            self._subs[topic].append(callback)
        if first and self.client.is_connected():
            self.client.subscribe(topic, qos=1)

    def publish(self, topic: str, payload: dict, retain: bool = False):
        payload = {**payload, "_t": time.time()}
        self.client.publish(topic, json.dumps(payload), qos=1, retain=retain)

    def close(self):
        self.client.loop_stop()
        self.client.disconnect()


def connect(cfg: dict, client_id: str) -> MqttBus:
    m = cfg["mqtt"]
    return MqttBus(m["host"], m["port"], client_id).start()
