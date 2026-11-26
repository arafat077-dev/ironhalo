"""A small MQTT broker in pure Python, so nothing extra needs installing on Windows.

    python broker.py          # listens on 127.0.0.1:1883

Already running another MQTT broker (e.g. Mosquitto)? It is used instead; demo.py detects a broker on port 1883.
"""
import asyncio
import logging
import sys
import warnings

warnings.filterwarnings("ignore")

HOST, PORT = "127.0.0.1", 1883
CONFIG = {
    "listeners": {"default": {"type": "tcp", "bind": f"{HOST}:{PORT}"}},
    "sys_interval": 0,
    "auth": {"allow-anonymous": True},
    "topic-check": {"enabled": False},
}


async def main():
    from amqtt.broker import Broker

    logging.basicConfig(level=logging.CRITICAL)
    broker = Broker(CONFIG)
    await broker.start()
    print(f"MQTT broker running on {HOST}:{PORT} (Ctrl+C to stop)")
    try:
        await asyncio.Event().wait()
    finally:
        await broker.shutdown()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        sys.exit(0)
