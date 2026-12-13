"""Tests for the association and violation rules in src/logic.py.

Run from the repository root:  python -m pytest tests/ -q
(These tests need no camera, model or GPU.)
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from logic import ViolationTracker, assign_ppe_to_persons, person_status, point_in_polygon


def test_helmet_assigned_to_its_person():
    persons = [{"box": [0, 0, 100, 300]}, {"box": [200, 0, 300, 300]}]
    ppe = [{"class": "helmet", "box": [30, 10, 70, 50]}]
    assigned = assign_ppe_to_persons(persons, ppe)
    assert assigned[0] == ["helmet"]
    assert assigned[1] == []


def test_overlapping_workers_helmet_counted_once():
    # Helmet centre is inside both person boxes; it must go to one only.
    persons = [{"box": [0, 0, 120, 300]}, {"box": [60, 0, 180, 300]}]
    ppe = [{"class": "helmet", "box": [70, 10, 110, 50]}]
    assigned = assign_ppe_to_persons(persons, ppe)
    total = sum(len(items) for items in assigned.values())
    assert total == 1


def test_status_rules():
    assert person_status(["helmet", "vest"]) == (False, "ok")
    assert person_status(["no_helmet", "vest"])[0] is True
    assert person_status(["helmet"])[1] == "vest_missing"


def test_point_in_zone():
    zone = [(0, 0), (100, 0), (100, 100), (0, 100)]
    assert point_in_polygon((50, 50), zone) is True
    assert point_in_polygon((150, 50), zone) is False


def test_one_alert_after_three_seconds():
    tracker = ViolationTracker(alert_after_seconds=3.0, window=10, min_frames=6)
    alerts = 0
    # Violation in the zone, one frame every 0.5 s, for 6 seconds.
    for step in range(13):
        if tracker.update(True, True, now_seconds=step * 0.5):
            alerts += 1
    assert alerts == 1


def test_no_alert_outside_zone_or_when_compliant():
    tracker = ViolationTracker(alert_after_seconds=3.0, window=10, min_frames=6)
    for step in range(13):
        assert tracker.update(True, False, now_seconds=step * 0.5) is False
    tracker = ViolationTracker(alert_after_seconds=3.0, window=10, min_frames=6)
    for step in range(13):
        assert tracker.update(False, True, now_seconds=step * 0.5) is False
