# IronHalo evaluation (offline agent)

**6/6 scenarios passed.** Missed stops: **0**. False stops: **0**.

| Scenario | Risk levels | Stopped | Agent decisions | First warning (s) | Stop (s) | Contact (s) | Warning lead (s) | Result |
|---|---|---|---|---|---|---|---|---|
| approach | CAUTION > DANGER > CRITICAL | yes | ALERT, SLOW_DOWN, REPORT_INCIDENT | 2.6 | 4.1 | 5.4 | 2.8 | PASS |
| walk_past | none | no | agent not called | - | - | - | - | PASS |
| caution_pass | CAUTION > SAFE | no | NO_ACTION, NO_ACTION | - | - | - | - | PASS |
| stand_near | DANGER > CAUTION > SAFE | no | ALERT, NO_ACTION, NO_ACTION | 0.0 | - | - | - | PASS |
| retreat | CRITICAL > DANGER > CAUTION > SAFE | yes | REPORT_INCIDENT, ALERT, NO_ACTION, REQUEST_RESUME | 0.0 | 0.0 | - | - | PASS |
| two_workers | CAUTION > DANGER > CRITICAL | yes | NO_ACTION, SLOW_DOWN, REPORT_INCIDENT | 4.1 | 5.67 | - | - | PASS |

## Summary

- The agent chose to do nothing on 6 of 15 events, each time with a stated reason.
- Alerts sent: 13. Incident reports: 3. Resume requests waiting for a human: 1.
- Fast path (risk + rules) per frame: mean 0.204 ms, 95th percentile 0.256 ms on a CPU (detector excluded).

These scenarios use scripted detections with known geometry, so they test the risk logic, rules, agent and guardrails exactly and repeatably. Detector accuracy (mAP) comes from the training notebook.
