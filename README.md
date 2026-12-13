# PPE Compliance Monitoring

AIC-304 Computer Vision CCP — Real-Time Vision-Based PPE Compliance
Monitoring. The system detects each worker in view, checks whether they
are wearing a helmet and a safety vest, tracks them across frames with
ByteTrack, and raises one alert per violation only after it lasts longer
than 3 seconds inside a marked danger zone. It runs locally on a laptop;
no footage leaves the premises.

## Repository structure

```
ppe-compliance-monitoring/
├── README.md                  this file
├── requirements.txt           pinned dependencies
├── notebooks/
│   └── PPE_Training_Colab.ipynb   detector training (Google Colab, GPU)
├── src/
│   ├── main.py                local app: detection + tracking + alerts
│   └── logic.py               PPE-to-person association + violation rule
├── tests/
│   └── test_logic.py          tests for the rules in logic.py
├── weights/                   trained weights go here (best.pt)
└── data/
    └── labelled_subset/       100+ frames labelled by the team
```

## How to train (Google Colab)

1. Open `notebooks/PPE_Training_Colab.ipynb` in Google Colab.
2. Runtime → Change runtime type → GPU.
3. Run all. The notebook downloads the Ultralytics Construction-PPE
   dataset, trains YOLOv8 (CNN family) and RT-DETR (transformer family),
   compares them on the same test set, collects failure cases, and
   downloads one `ppe_results.zip` with the best weights, comparison
   tables and failure images.
4. Unzip it and put `best.pt` in `weights/`. If RT-DETR wins the
   comparison, change `best_weights` in notebook Section 8 before
   exporting (the notebook then loads it as RT-DETR automatically),
   submit only the winning model's weights (GitHub rejects files over
   100 MB), and run the local app with `--model-type rtdetr`.

Before the final training run, add the team's own labelled frames
(`data/labelled_subset/`) to the training split, as the brief requires
at least 100 frames labelled by the team.

## How to run locally (VS Code / laptop)

```bash
pip install -r requirements.txt
python src/main.py --weights weights/best.pt --source 0
```

`--source` takes `0` for the webcam or a video file path. Add
`--save demo.mp4` to record the annotated video for the demo. To mark a
danger zone smaller than the whole frame, pass its corners as fractions
of the frame size, for example:

```bash
python src/main.py --weights weights/best.pt --source site.mp4 \
    --zone "0.1,0.3;0.9,0.3;0.9,1.0;0.1,1.0"
```

Alerts are written to `alerts/alert_log.csv` with a snapshot per alert in
`alerts/`. The head area is blurred in stored snapshots; raw video is
not stored unless `--save` is used.

## Design choices

- **Association:** a helmet/vest belongs to the person whose box contains
  the PPE box centre; when workers overlap, the person overlapped most
  wins it, so one helmet is never counted for two workers
  (`src/logic.py`).
- **Tracking:** ByteTrack (through Ultralytics) gives each worker a
  persistent ID, so one violation raises one alert, not one per frame.
- **Violation rule:** no_helmet / no_vest assigned, or helmet / vest
  missing. Flickering detections are smoothed (violation must appear in
  at least 6 of the last 10 frames) and must last 3 seconds inside the
  danger zone before an alert fires.
- **Privacy:** only blurred snapshots and alert records are stored;
  footage stays on the local machine.

## Results (fill in from the notebook's comparison.csv)

| Model | mAP@0.5 | mAP@0.5:0.95 | Person recall | no_helmet recall | fps (GPU) |
|---|---|---|---|---|---|
| YOLOv8s | | | | | |
| RT-DETR-L | | | | | |

Acceptance targets (Deliverable 1): Person recall ≥ 0.90 and
no_helmet recall ≥ 0.85 on the held-out test set.
Hardware used for training: _state the Colab GPU here_. Random seed: 42.

Chosen detector and why: _one or two sentences once results are in._

## Team and individual contributions

| Member | Contribution |
|---|---|
| _name / roll number_ | |
| _name / roll number_ | |
| _name / roll number_ | |

## Known limitations

- Snapshot face blurring covers the top 25% of the person box (head
  area); it is not a face detector.
- A worker whose helmet or vest is simply not detected is treated as a
  violation after smoothing; the 3-second rule and frame smoothing are
  there to keep false alarms low.
