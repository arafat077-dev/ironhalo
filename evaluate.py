"""Score the whole system on the scripted scenarios and write the results table.

    python evaluate.py               # offline policy: repeatable, no internet
    python evaluate.py --agent auto  # Gemini, if GEMINI_API_KEY is in .env

Writes docs/evaluation.md (put the table in your report) and docs/evaluation.json.
"""
import argparse
import json
import sys
from pathlib import Path

import yaml

from ironhalo.agent import OfflinePolicy, make_agent
from ironhalo.harness import run_scenario
from ironhalo.scenarios import EXPECTED, SCENARIOS


def f(v):
    return "-" if v is None else v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", choices=["offline", "auto"], default="offline")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path("configs/settings.yaml").read_text())
    agent = OfflinePolicy() if args.agent == "offline" else make_agent(cfg)

    results = []
    for name in SCENARIOS:
        r, exp = run_scenario(name, cfg, agent), EXPECTED[name]
        r["checks"] = {"levels": r["levels"] == exp["levels"], "stop": r["stopped"] == exp["stop"],
                       "agent": r["agent_actions"] == exp["agent"]}
        r["passed"] = all(r["checks"].values())
        results.append(r)

    n_pass = sum(r["passed"] for r in results)
    missed = sum(EXPECTED[r["scenario"]]["stop"] and not r["stopped"] for r in results)
    false_stop = sum(not EXPECTED[r["scenario"]]["stop"] and r["stopped"] for r in results)
    silent = sum(r["agent_actions"].count("NO_ACTION") for r in results)
    events = sum(len(r["agent_actions"]) for r in results)
    lines = [f"# IronHalo evaluation ({agent.name} agent)", "",
             f"**{n_pass}/{len(results)} scenarios passed.** Missed stops: **{missed}**. "
             f"False stops: **{false_stop}**.", "",
             "| Scenario | Risk levels | Stopped | Agent decisions | First warning (s) | Stop (s) | "
             "Contact (s) | Warning lead (s) | Result |", "|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        lines.append(f"| {r['scenario']} | {' > '.join(r['levels']) or 'none'} | {'yes' if r['stopped'] else 'no'} | "
                     f"{', '.join(r['agent_actions']) or 'agent not called'} | {f(r['first_warning_t'])} | "
                     f"{f(r['stop_t'])} | {f(r['reach_t'])} | {f(r['warning_lead_s'])} | "
                     f"{'PASS' if r['passed'] else 'FAIL'} |")
    lines += ["", "## Summary", "",
              f"- The agent chose to do nothing on {silent} of {events} events, each time with a stated reason.",
              f"- Alerts sent: {sum(r['alerts'] for r in results)}. Incident reports: "
              f"{sum(r['incidents'] for r in results)}. Resume requests waiting for a human: "
              f"{sum(r['approvals'].count('pending') for r in results)}.",
              f"- Fast path (risk + rules) per frame: mean {max(r['step_ms_mean'] for r in results):.3f} ms, "
              f"95th percentile {max(r['step_ms_p95'] for r in results):.3f} ms on a CPU (detector excluded).",
              "", "These scenarios use scripted detections with known geometry, so they test the risk logic, rules, "
              "agent and guardrails exactly and repeatably. Detector accuracy (mAP) comes from the training notebook."]
    Path("docs").mkdir(exist_ok=True)
    Path("docs/evaluation.md").write_text("\n".join(lines) + "\n")
    Path("docs/evaluation.json").write_text(json.dumps(
        [{k: v for k, v in r.items() if k != "decisions"} for r in results], indent=2))
    print("\n".join(lines))
    sys.exit(0 if n_pass == len(results) else 1)


if __name__ == "__main__":
    main()
