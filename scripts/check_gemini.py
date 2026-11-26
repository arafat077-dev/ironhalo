"""Check that the Gemini agent can work, and say exactly what is wrong if not.

    python scripts/check_gemini.py

Reads the key from .env (it never prints the key), then tries three things:
1. the key is accepted and the configured model exists,
2. a plain one-line answer,
3. a call with a tool, the way the IronHalo agent uses Gemini.
If the configured model does not work, it tries the other Flash models your key can use
and writes the first one that passes into configs/settings.yaml.
"""
import logging
import os
import re
import sys

import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ironhalo.agent import explain_error, load_dotenv  # noqa: E402

HINTS = {
    400: "The key is wrong. Copy it again from aistudio.google.com/apikey into .env "
         "(one line: GEMINI_API_KEY=AIza..., no quotes or spaces).",
    401: "The key is not accepted. Create a new one at aistudio.google.com/apikey.",
    403: "The key is not allowed to use the Gemini API. Create a key in Google AI Studio "
         "(not Google Cloud Console), or remove the key's API restrictions.",
    404: "This model name does not exist for your key. Pick one from the list printed above "
         "and set it as agent: model: in configs/settings.yaml.",
    429: "Free-tier limit reached. Wait a minute and try again, or set agent: model: to a lighter "
         "model from the list above (for example a 'flash-lite' one).",
}


def step(title, fn):
    print(f"\n{title} ...", end=" ")
    try:
        out = fn()
        print("OK")
        return out
    except Exception as e:  # noqa: BLE001
        print("FAILED\n   ", explain_error(e))
        hint = HINTS.get(getattr(e, "code", None))
        if hint:
            print("    What to do:", hint)
        return None


def main():
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    load_dotenv()
    key = os.environ.get("GEMINI_API_KEY", "")
    model = yaml.safe_load(open("configs/settings.yaml"))["agent"]["model"]
    if not key or key.startswith("paste"):
        sys.exit("No key: put GEMINI_API_KEY=... in the .env file in the project folder.")
    print(f"Key found in .env ({len(key)} characters). Model in settings: {model}")
    logging.getLogger("google_genai").setLevel(logging.ERROR)   # hide a harmless SDK notice

    from google import genai
    from google.genai import types
    client = genai.Client(api_key=key)

    names = step("1. Key accepted, listing models", lambda: [
        m.name.split("/")[-1] for m in client.models.list()
        if "generateContent" in (m.supported_actions or []) and "flash" in m.name])
    if names:
        print("    Flash models your key can use:", ", ".join(sorted(names)[:12]))

    def get_zone_state() -> dict:
        """Current machine state and workers near it."""
        return {"machine": "STOPPED", "workers_near": 1}

    def works(m: str) -> bool:
        ok = step(f"2. Plain answer with {m}", lambda: print("    Gemini says:", client.models.generate_content(
            model=m, contents="Reply with the word OK.").text.strip()) or True)
        return bool(ok) and bool(step(f"3. Tool call with {m} (how the agent works)", lambda: print(
            "    Gemini says:", " ".join(client.models.generate_content(
                model=m, contents="Check the zone state with your tool, then summarise it in one sentence.",
                config=types.GenerateContentConfig(tools=[get_zone_state])).text.split())) or True))

    if works(model):
        print(f"\nAll OK with {model}. Run the demo: the dashboard should show 'gemini', not 'offline'.")
        return

    def version(m):
        nums = re.findall(r"\d+(?:\.\d+)?", m)
        return float(nums[0]) if nums else 0.0
    others = [m for m in (names or []) if m != model and not re.search(r"image|omni|preview|tts|live", m)]
    others.sort(key=lambda m: ("lite" in m, -version(m)))     # newest full Flash first, then lite
    for m in others[:6]:
        print(f"\nTrying {m} instead.")
        if works(m):
            text = open("configs/settings.yaml", encoding="utf-8").read()
            text = re.sub(r"(?m)^(\s+model:\s*)gemini[^\s#]*", lambda g: g.group(1) + m, text, count=1)
            open("configs/settings.yaml", "w", encoding="utf-8").write(text)
            print(f"\nAll OK with {m}. I set 'model: {m}' in configs/settings.yaml.\n"
                  "Run the demo: the dashboard should show 'gemini', not 'offline'.")
            return
    print("\nNo model worked. Send the messages above to your teammate or Claude.")


if __name__ == "__main__":
    main()
