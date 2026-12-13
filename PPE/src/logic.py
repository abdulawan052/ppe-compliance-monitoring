"""PPE-to-person association and violation logic.

This file has no camera or model code in it, so the rules can be tested
on their own (see tests/test_logic.py) and explained easily in the report.

Association rule (brief, Deliverable 1 task 3):
    A helmet / vest / no_helmet / no_vest box belongs to a person when the
    centre of the PPE box falls inside that person's box. If workers
    overlap and the centre falls inside more than one person box, the PPE
    item is given to the person it overlaps most (overlap area divided by
    the PPE box area), so one helmet is never counted for two workers.

Violation rule (brief, Deliverable 1 task 5):
    A worker is in violation when a no_helmet or no_vest box is assigned
    to them, or when no helmet / no vest is assigned to them. Detections
    flicker, so a single bad frame does not count: the worker must look
    non-compliant in at least `min_frames` of the recent frames, and the
    violation must then last longer than `alert_after_seconds` while the
    worker is inside the danger zone. One alert is raised per violation
    episode; the episode ends when the worker looks compliant again.
"""

from collections import deque


def box_centre(box):
    """Return the (x, y) centre of a box [x1, y1, x2, y2]."""
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def box_area(box):
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def overlap_area(box_a, box_b):
    """Area where two boxes overlap (0 when they do not touch)."""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def point_in_polygon(point, polygon):
    """True when `point` is inside `polygon` (list of (x, y) corners)."""
    x, y = point
    inside = False
    count = len(polygon)
    for i in range(count):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % count]
        # Does this edge cross the horizontal line through the point?
        if (y1 > y) != (y2 > y):
            x_cross = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < x_cross:
                inside = not inside
    return inside


def assign_ppe_to_persons(persons, ppe_items):
    """Assign each PPE item to at most one person.

    persons:   list of dicts with at least {"box": [x1, y1, x2, y2]}
    ppe_items: list of dicts with {"class": name, "box": [...]}

    Returns a dict: person index -> list of PPE class names assigned.
    """
    assigned = {index: [] for index in range(len(persons))}

    for item in ppe_items:
        centre = box_centre(item["box"])
        best_person = None
        best_score = 0.0

        for index, person in enumerate(persons):
            pbox = person["box"]
            centre_inside = (
                pbox[0] <= centre[0] <= pbox[2]
                and pbox[1] <= centre[1] <= pbox[3]
            )
            if not centre_inside:
                continue
            # Overlapping workers: the person this PPE box overlaps most
            # (relative to the PPE box size) wins it.
            score = overlap_area(item["box"], pbox) / (box_area(item["box"]) + 1e-9)
            if score > best_score:
                best_score = score
                best_person = index

        if best_person is not None:
            assigned[best_person].append(item["class"])

    return assigned


def person_status(ppe_classes):
    """Return (is_violation, reason) from the PPE classes on one person."""
    if "no_helmet" in ppe_classes:
        return True, "no_helmet"
    if "no_vest" in ppe_classes:
        return True, "no_vest"
    if "helmet" not in ppe_classes:
        return True, "helmet_missing"
    if "vest" not in ppe_classes:
        return True, "vest_missing"
    return False, "ok"


class ViolationTracker:
    """Turns per-frame violation flags into one alert per episode.

    One tracker object is kept per tracked worker (per ByteTrack ID).
    Call `update()` once per frame with the current time in seconds.
    It returns True only on the single frame where an alert should fire.
    """

    def __init__(self, alert_after_seconds=3.0, window=10, min_frames=6):
        self.alert_after_seconds = alert_after_seconds
        self.recent = deque(maxlen=window)
        self.min_frames = min_frames
        self.violation_started_at = None
        self.alert_sent = False

    def update(self, is_violation, in_danger_zone, now_seconds):
        self.recent.append(bool(is_violation and in_danger_zone))

        # Flicker smoothing: only trust the violation when it appears in
        # at least `min_frames` of the recent frames.
        smoothed_violation = sum(self.recent) >= self.min_frames

        if not smoothed_violation:
            # Worker looks compliant again: the episode is over.
            if sum(self.recent) == 0:
                self.violation_started_at = None
                self.alert_sent = False
            return False

        if self.violation_started_at is None:
            self.violation_started_at = now_seconds
            return False

        lasted = now_seconds - self.violation_started_at
        if lasted >= self.alert_after_seconds and not self.alert_sent:
            self.alert_sent = True
            return True

        return False
