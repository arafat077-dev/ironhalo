"""Core logic: geometry, risk estimation, rules. Run all tests with:  pytest -q"""
from pathlib import Path

import numpy as np
import pytest
import yaml

from ironhalo.geometry import GroundMapper, closest_approach, point_to_segment
from ironhalo.risk import RiskEstimator, classify, slope
from ironhalo.rules import SafetyRules
from ironhalo.scenarios import MACHINE, person
from ironhalo.types import PairRisk

CFG = yaml.safe_load((Path(__file__).parent.parent / "configs/settings.yaml").read_text())


def mapper():
    return GroundMapper(CFG["geometry"])


def test_point_to_segment():
    d, q = point_to_segment(np.array([5.0, 3.0]), np.array([0.0, 0.0]), np.array([10.0, 0.0]))
    assert d == 3.0 and list(q) == [5.0, 0.0]
    d, _ = point_to_segment(np.array([13.0, 4.0]), np.array([0.0, 0.0]), np.array([10.0, 0.0]))
    assert d == 5.0                                   # beyond the end: distance to the endpoint


def test_person_height_ruler_gives_metres():
    """A 1.7 m worker drawn 68 px tall -> 40 px/m. Standing 160 px left of the machine = 4 m."""
    est = RiskEstimator(CFG["risk"], mapper())
    r = est.update([MACHINE, person(2, MACHINE.box[0] - 160, MACHINE.box[3])], 0.0)[0]
    assert r.distance_m == pytest.approx(4.0)


def test_foot_inside_machine_box_counts_as_contact():
    est = RiskEstimator(CFG["risk"], mapper())
    x1, y1, x2, y2 = MACHINE.box
    r = est.update([MACHINE, person(2, (x1 + x2) / 2, y2 - 5)], 0.0)[0]
    assert r.distance_m == 0.0 and r.level == "CRITICAL"


def test_closest_approach_separates_passing_from_heading_in():
    a, b = np.array([0.0, 0.0]), np.array([6.0, 0.0])
    passing = closest_approach(np.array([-8.0, 8.0]), np.array([1.8, 0.0]), a, b, 5.0)
    heading = closest_approach(np.array([-8.0, 0.0]), np.array([2.0, 0.0]), a, b, 5.0)
    assert passing == pytest.approx(8.0) and heading == pytest.approx(0.0)


def test_classify_levels():
    c = CFG["risk"]
    assert classify(12, None, c) == "SAFE"
    assert classify(8, None, c) == "CAUTION"
    assert classify(4, None, c) == "DANGER"
    assert classify(8, 2.5, c) == "DANGER"             # time-to-collision can raise the level
    assert classify(1.5, None, c) == "CRITICAL"
    assert classify(6, 1.0, c) == "CRITICAL"


def test_slope_is_least_squares():
    assert slope([(0, 10), (1, 8), (2, 6)]) == pytest.approx(-2.0)


def test_closing_speed_and_ttc_from_motion():
    est = RiskEstimator(CFG["risk"], mapper())
    x0 = MACHINE.box[0] - 8 * 40
    for i in range(31):                                 # 1 s at 30 fps, walking in at 2 m/s
        r = est.update([MACHINE, person(2, x0 + 80 * i / 30, MACHINE.box[3])], i / 30)[0]
    assert r.closing_mps == pytest.approx(2.0, abs=0.05)
    assert r.ttc_s == pytest.approx(r.distance_m / 2.0, rel=0.05)


def test_standing_still_has_no_ttc():
    est = RiskEstimator(CFG["risk"], mapper())
    for i in range(30):
        r = est.update([MACHINE, person(2, MACHINE.box[0] - 200, MACHINE.box[3])], i / 30)[0]
    assert r.ttc_s is None and r.closing_mps == pytest.approx(0.0, abs=1e-6)


def risk(level, d=5.0):
    return [PairRisk(1, 9, d, 0.0, None, level)]


def test_rules_escalate_immediately():
    rules = SafetyRules(clear_frames=15)
    ev = rules.step(risk("CRITICAL", 1.0), 0.0, 0)
    assert ev.level == "CRITICAL" and ev.action == "STOP"


def test_rules_hysteresis_prevents_flicker():
    rules = SafetyRules(clear_frames=15)
    rules.step(risk("DANGER"), 0, 0)
    flips = [rules.step(risk("CAUTION" if i % 2 else "DANGER"), i / 30, i) for i in range(1, 60)]
    assert all(e is None for e in flips)                # bouncing at the boundary: no new events
    events = [e for i in range(15) if (e := rules.step(risk("CAUTION"), 2 + i / 30, 60 + i))]
    assert len(events) == 1 and events[0].level == "CAUTION"   # drops only after a calm streak


def test_rules_report_worst_pair():
    rules = SafetyRules()
    ev = rules.step([PairRisk(1, 9, 8.0, 0, None, "CAUTION"), PairRisk(2, 9, 3.0, 0, None, "DANGER")], 0, 0)
    assert ev.person_id == 2 and ev.level == "DANGER"


def test_operator_in_the_cab_is_not_a_worker_at_risk():
    """Person sitting up inside the machine's box: its operator, no risk pair."""
    x1, y1, x2, y2 = MACHINE.box
    operator = person(5, (x1 + x2) / 2, y1 + 0.5 * (y2 - y1))      # feet half-way up the machine
    est = RiskEstimator(CFG["risk"], mapper())
    assert est.update([MACHINE, operator], 0.0) == []


def test_worker_standing_in_front_of_machine_still_counts():
    """Feet at the machine's ground line, box overlapping the machine in the image: still a worker."""
    x1, y1, x2, y2 = MACHINE.box
    est = RiskEstimator(CFG["risk"], mapper())
    r = est.update([MACHINE, person(6, (x1 + x2) / 2, y2)], 0.0)
    assert len(r) == 1 and r[0].level == "CRITICAL"


def test_operator_of_a_machine_cut_off_by_the_frame_edge():
    """Machine box reaches the bottom of the frame (camera very close): a person fully inside it is its operator."""
    from ironhalo.types import Detection
    m = Detection(1, "excavator", "machine", 0.9, (600, 0, 1260, 720), (1280, 720))
    op = Detection(2, "person", "person", 0.9, (680, 190, 960, 716), (1280, 720))
    walker = Detection(3, "person", "person", 0.9, (400, 300, 700, 716), (1280, 720))   # half outside: a worker
    est = RiskEstimator(CFG["risk"], mapper())
    assert [r.person_id for r in est.update([m, op, walker], 0.0)] == [3]
