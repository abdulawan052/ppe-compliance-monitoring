"""Local PPE compliance app: detection + tracking + violation alerts.

Runs on the team laptop in VS Code (Deliverable 1 pipeline, and the base
for the Deliverable 2 local deployment). Training happens separately in
Google Colab; this app only loads the trained weights.

Examples:
    python src/main.py --weights weights/best.pt --source 0
    python src/main.py --weights weights/best.pt --source site.mp4 --save out.mp4

Danger zone:
    By default the whole frame is the danger zone. To mark a smaller
    zone, pass its corners as fractions of the frame width/height, e.g.
    --zone "0.1,0.3;0.9,0.3;0.9,1.0;0.1,1.0"
    A worker counts as inside the zone when the bottom centre of their
    box (their feet) is inside the polygon.

Alerts:
    One alert per worker per violation episode, only after the violation
    lasts 3 seconds inside the zone (see src/logic.py). Each alert is
    written to alerts/alert_log.csv with a snapshot in alerts/. In the
    snapshot the top part of the worker's box (head area) is blurred, so
    stored snapshots do not show faces clearly. Raw video is not stored
    unless --save is used for the demo recording.
"""

import argparse
import csv
import os
import time
from datetime import datetime

import cv2
from ultralytics import RTDETR, YOLO

from logic import ViolationTracker, assign_ppe_to_persons, person_status, point_in_polygon

PERSON_CLASS = "Person"  # class name in the Construction-PPE dataset
PPE_CLASSES = {"helmet", "vest", "no_helmet", "no_vest"}


def parse_zone(text):
    """Turn "0.1,0.3;0.9,0.3;0.9,1.0;0.1,1.0" into [(0.1, 0.3), ...]."""
    if not text:
        return None
    corners = []
    for part in text.split(";"):
        x_text, y_text = part.split(",")
        corners.append((float(x_text), float(y_text)))
    return corners


def blur_head_area(frame, person_box):
    """Blur the top 25% of a person box in a copy of the frame.

    Simple privacy step for stored snapshots. It is an approximation of
    the face area, not a face detector; say so in the report.
    """
    snapshot = frame.copy()
    x1, y1, x2, y2 = [int(value) for value in person_box]
    head_bottom = y1 + max(1, (y2 - y1) // 4)
    head = snapshot[y1:head_bottom, x1:x2]
    if head.size:
        snapshot[y1:head_bottom, x1:x2] = cv2.GaussianBlur(head, (51, 51), 0)
    return snapshot


def save_alert(frame, person_box, track_id, reason, alert_dir, log_path):
    """Save a blurred snapshot and one row in the alert log."""
    os.makedirs(alert_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    file_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    snapshot_name = f"alert_track{track_id}_{file_stamp}.jpg"
    snapshot = blur_head_area(frame, person_box)
    cv2.imwrite(os.path.join(alert_dir, snapshot_name), snapshot)

    write_header = not os.path.exists(log_path)
    with open(log_path, "a", newline="") as log_file:
        writer = csv.writer(log_file)
        if write_header:
            writer.writerow(["timestamp", "track_id", "reason", "snapshot"])
        writer.writerow([timestamp, track_id, reason, snapshot_name])

    print(f"ALERT {timestamp} track {track_id}: {reason} -> {snapshot_name}")


def main():
    parser = argparse.ArgumentParser(description="PPE compliance monitoring")
    parser.add_argument("--weights", default="weights/best.pt",
                        help="trained weights from the Colab notebook")
    parser.add_argument("--model-type", choices=["yolo", "rtdetr"], default="yolo",
                        help="which detector won in Colab (default: yolo); "
                             "use rtdetr if RT-DETR won the comparison")
    parser.add_argument("--source", default="0",
                        help="0 for webcam, or a video file path")
    parser.add_argument("--conf", type=float, default=0.25,
                        help="detection confidence threshold")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="inference image size (smaller = faster)")
    parser.add_argument("--zone", default="",
                        help='danger-zone corners as frame fractions, '
                             'e.g. "0.1,0.3;0.9,0.3;0.9,1.0;0.1,1.0"')
    parser.add_argument("--alert-after", type=float, default=3.0,
                        help="seconds a violation must last before alerting")
    parser.add_argument("--save", default="",
                        help="optional output video path (for the demo)")
    args = parser.parse_args()

    zone_fractions = parse_zone(args.zone)
    source = int(args.source) if args.source.isdigit() else args.source

    model = RTDETR(args.weights) if args.model_type == "rtdetr" else YOLO(args.weights)
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise SystemExit(f"Could not open source: {args.source}")

    writer = None
    trackers = {}  # track_id -> ViolationTracker
    previous_time = time.time()
    fps = 0.0

    alert_dir = "alerts"
    log_path = os.path.join(alert_dir, "alert_log.csv")

    while True:
        ok, frame = capture.read()
        if not ok:
            break

        height, width = frame.shape[:2]
        if zone_fractions:
            zone = [(x * width, y * height) for x, y in zone_fractions]
        else:
            zone = [(0, 0), (width, 0), (width, height), (0, height)]

        # ByteTrack gives each worker a persistent ID across frames.
        result = model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            conf=args.conf,
            imgsz=args.imgsz,
            verbose=False,
        )[0]

        persons = []
        ppe_items = []
        if result.boxes is not None and len(result.boxes):
            track_ids = result.boxes.id
            for i in range(len(result.boxes)):
                class_name = result.names[int(result.boxes.cls[i])]
                box = result.boxes.xyxy[i].tolist()
                if class_name == PERSON_CLASS:
                    track_id = int(track_ids[i]) if track_ids is not None else -1
                    persons.append({"box": box, "track_id": track_id})
                elif class_name in PPE_CLASSES:
                    ppe_items.append({"class": class_name, "box": box})

        assigned = assign_ppe_to_persons(persons, ppe_items)
        now = time.time()

        # Draw the danger zone.
        zone_points = [(int(x), int(y)) for x, y in zone]
        for i in range(len(zone_points)):
            cv2.line(frame, zone_points[i],
                     zone_points[(i + 1) % len(zone_points)], (0, 165, 255), 2)

        for index, person in enumerate(persons):
            box = person["box"]
            track_id = person["track_id"]
            is_violation, reason = person_status(assigned[index])

            feet = ((box[0] + box[2]) / 2.0, box[3])
            in_zone = point_in_polygon(feet, zone)

            if track_id not in trackers:
                trackers[track_id] = ViolationTracker(
                    alert_after_seconds=args.alert_after
                )
            alert_now = trackers[track_id].update(is_violation, in_zone, now)
            if alert_now:
                save_alert(frame, box, track_id, reason, alert_dir, log_path)

            colour = (0, 0, 255) if (is_violation and in_zone) else (0, 180, 0)
            label = f"ID {track_id} {'VIOLATION: ' + reason if is_violation else 'OK'}"
            x1, y1, x2, y2 = [int(value) for value in box]
            cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 2)
            cv2.putText(frame, label, (x1, max(y1 - 6, 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)

        # Simple FPS counter for the deployment measurements.
        current_time = time.time()
        if current_time > previous_time:
            fps = 0.9 * fps + 0.1 * (1.0 / (current_time - previous_time))
        previous_time = current_time
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

        if args.save:
            if writer is None:
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(args.save, fourcc, 25, (width, height))
            writer.write(frame)

        cv2.imshow("PPE Compliance Monitoring (q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    capture.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
