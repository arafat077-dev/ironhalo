"""Start the machine simulator and the agent service (the MQTT broker must be running).

    python services.py

The agent uses Gemini when GEMINI_API_KEY is in .env, otherwise the offline policy.
"""
import time
from pathlib import Path

import yaml

from ironhalo.bus import Topics, connect
from ironhalo.services import AgentService, MachineSim
from ironhalo.store import Store


def main():
    cfg = yaml.safe_load(Path("configs/settings.yaml").read_text())
    topics, store = Topics(cfg["mqtt"]["prefix"]), Store(cfg["db_path"])
    MachineSim(connect(cfg, "machine-sim"), store, topics)
    AgentService(connect(cfg, "agent-service"), store, topics, cfg)
    print("Services running (Ctrl+C to stop)")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
