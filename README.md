# PPE Compliance Monitoring

AIC-304 Computer Vision CCP — Real-Time Vision-Based PPE Compliance Monitoring.

The system detects each worker in a camera feed, checks whether they are
wearing a helmet and a safety vest, tracks them with a persistent ID
(ByteTrack), and raises an alert when a violation lasts longer than
3 seconds inside a marked danger zone. It runs locally on a laptop —
no footage leaves the site.

## Team

| Name | Roll Number |
|---|---|
| Talha Rehman | 01-136232-048 |
| Abdul Rehman | 01-136232-052 |

BS Artificial Intelligence, Bahria University Islamabad.

## Results

Two detector families were fine-tuned on the same dataset and compared on
the same held-out test set (Google Colab GPU):

| Model | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall | Speed (GPU) |
|---|---|---|---|---|---|
| YOLOv8s | 0.799 | 0.5793 | 0.893 | 0.7466 | 77.9 fps |
| RT-DETR-L | 0.8421 | 0.6165 | 0.9024 | 0.7992 | 28.3 fps |

Per-class recall for the five project classes:

| Class | YOLOv8s | RT-DETR-L |
|---|---|---|
| Person | 0.9106 | 0.9418 |
| helmet | 0.8324 | 0.8571 |
| vest | 0.8912 | 0.9498 |
| no_helmet | 0.6293 | 0.7151 |
| no_vest | 0.6846 | 0.7308 |

Acceptance check against the brief: Person recall target (≥ 0.90) is met
by both models. The no_helmet recall target (≥ 0.85) is not yet met —
bare heads are small objects with fewer training examples.

**Improved run (Run 2):** YOLOv8s retrained at 960 px for 100 epochs with
oversampling of bare-head examples (`PPE_Training_Colab_Run2 (1).ipynb`).
Results: mAP@0.5 **0.8301**, Person recall **0.9418**, helmet recall
0.8810, vest recall 0.9500, no_helmet recall **0.7018** (improved from
0.6293, still below the 0.85 target — adding team-labelled frames is the
planned next step).

**Chosen detector: YOLOv8s (Run 2 weights).** RT-DETR-L is slightly more
accurate, but YOLOv8s is about 2.7× faster, which matters for running in
real time on a laptop CPU. The trained weights are in `best.pt`.

## Local Deployment and Optimisation

Measured on the team laptop CPU with recorded 1080p construction footage
(`python main.py --source site.mp4`), smaller input size optimisation:

| Input size | Speed (laptop CPU) |
|---|---|
| 640 px (default) | 4.4 fps |
| 416 px | 8.2 fps |
| 320 px | **10.8 fps** |

At 320 px the system meets the brief target of at least 10 fps end to end
on a laptop CPU, with tracking IDs and OK/violation labels remaining
correct on the demo footage. Recommended run command:

```bash
python main.py --weights best.pt --source site.mp4 --imgsz 320 --save demo.mp4
```

For live CCTV on site, the same program takes the camera RTSP stream as
the source: `--source rtsp://camera-address/stream`. Processing stays
local; only blurred snapshots and alert records are stored.

## Repository Contents

| File / Folder | Description |
|---|---|
| `CV_Training_Module_1.ipynb` | Colab training notebook (Run 1) with outputs: dataset download, YOLOv8 + RT-DETR training, evaluation, failure cases, ONNX export |
| `PPE_Training_Colab_Run2 (1).ipynb` | Improved training run: 960 px, 100 epochs, bare-head oversampling |
| `main.py` | Local application: detection + ByteTrack tracking + violation alerts |
| `logic.py` | PPE-to-person association and the 3-second violation rule |
| `tests/test_logic.py` | Unit tests for the violation logic |
| `best.pt` | Trained YOLOv8s weights |
| `requirements.txt` | Pinned dependencies |
| `weights/` | Weights folder (placeholder notes) |
| `data/labelled_subset/` | Team-labelled subset folder (placeholder notes) |
| `demo.mp4` | 2-minute demo video showing tracking IDs and alerts |

## Dataset

[Ultralytics Construction-PPE](https://docs.ultralytics.com/datasets/detect/construction-ppe)
— 1,000 construction-site images, 12 classes. This project uses five of
them: `Person`, `helmet`, `no_helmet`, `vest`, `no_vest`. The notebook
downloads the dataset automatically; no account or API key is needed.

## How to Run

Training (Google Colab, GPU runtime): open `CV_Training_Module_1.ipynb`
and Run all.

Local application (laptop, VS Code):

```bash
pip install -r requirements.txt
python main.py --weights best.pt --source 0
```

`--source 0` uses the webcam; pass a video file path instead to process a
recording. Add `--save demo.mp4` to record the annotated output. By
default the whole frame is the danger zone; mark a smaller zone with
`--zone "0.1,0.3;0.9,0.3;0.9,1.0;0.1,1.0"` (corners as fractions of
frame width/height).

Each alert is written to `alerts/alert_log.csv` with a snapshot in
`alerts/`. The head area in stored snapshots is blurred for privacy;
raw video is not stored unless `--save` is used.

Run the logic tests with:

```bash
python tests/test_logic.py
```

## How It Works

1. **Detection** — YOLOv8s finds persons, helmets, vests and missing-PPE
   regions (`no_helmet`, `no_vest`) in each frame.
2. **Association** — a helmet or vest belongs to a person when its centre
   falls inside that person's box; a `no_helmet` / `no_vest` box on a
   person flags a violation directly.
3. **Tracking** — ByteTrack keeps a persistent ID per worker across
   frames.
4. **Violation logic** — one alert per worker per violation episode,
   only after the violation lasts 3 seconds inside the danger zone,
   with smoothing so flickering detections do not cause false alerts.

## Acknowledgements

Dataset: Ultralytics Construction-PPE (CC BY 4.0). Detection library:
[Ultralytics](https://github.com/ultralytics/ultralytics) (YOLOv8,
RT-DETR, ByteTrack).
