# Video Crowd Capacity Verification

This Python 3.11 project analyzes uploaded, pre-recorded video for aggregate
person counts inside configured polygon zones. It produces operator-facing
alerts only; it has no facial recognition, identity persistence, RTSP handling,
or automated physical controls.

## Colab setup

```python
!pip install -q -r requirements.txt
```

## Kaggle test-video download

Do **not** paste a Kaggle API key into a notebook or source file. In Colab,
open the Secrets panel, add `KAGGLE_USERNAME` and `KAGGLE_KEY`, enable notebook
access for both, then run:

```python
!python data/download_datasets.py
```

This downloads the Kaggle Mall Dataset and UCSD Pedestrian Dataset to
`/content/data/mall` and `/content/data/ucsd`. It reads the credentials only
from Colab Secrets; outside Colab, set `KAGGLE_USERNAME` and `KAGGLE_KEY` as
process environment variables. Use `--dataset mall` or `--dataset ucsd` to
download one dataset, and `--overwrite` to replace a prior download.

Some Kaggle datasets use folders of numbered frames rather than a video file.
Normalize them before calling `VideoCapacityRunner`:

```python
!python data/prepare_video.py /content/data/ucsd/frames /content/data/ucsd.mp4 --fps 10
```

`prepare_video.py` naturally orders supported image filenames and writes an
MP4 with OpenCV's `VideoWriter`, so the runner always receives one video file.

## Validation data order

1. Run `tests/test_state_machine.py` first. Its hand-written
   `(timestamp, raw_count, confidence)` sequences verify dwell time, confidence
   weighting, and hysteresis with no video input.
2. Run the end-to-end pipeline on the Mall Dataset and compare per-frame or
   interval counts with its head-count annotations.
3. Use the UCSD Pedestrian Dataset to inspect state changes during gradual
   density increases and decreases.
4. Use crowd, train-station, or festival stock footage from Pexels or Pixabay
   as a visual-only check for detection boxes and zone overlays.
5. Finish with a self-filmed clip of 5-10 people entering and leaving a
   marked zone, whose ground-truth count is known exactly.

Choose a downloaded video path, then configure zones in its pixel coordinate
system and run:

```python
from capacity.config import ZoneCapacityConfig
from capacity.verifier import CapacityVerifier
from capacity.video_runner import VideoCapacityRunner, VideoRunnerConfig
from inference.detector import PersonDetector
from inference.tracker import PersonTracker
from inference.zones import Zone

zones = [
    Zone("gate-a", ((100, 100), (600, 100), (600, 500), (100, 500))),
]
verifier = CapacityVerifier([
    ZoneCapacityConfig("gate-a", max_count=20, min_dwell_seconds=20),
])
runner = VideoCapacityRunner(
    PersonDetector("yolov8n.pt"),
    PersonTracker("yolov8n.pt"),
    zones,
    verifier,
    config=VideoRunnerConfig.fast_mode(4),  # Use full_mode() for every frame.
)
result = runner.run_file(
    "/content/input.mp4",
    "/content/annotated.mp4",
    "/content/capacity_samples.csv",
    "/content/capacity_samples.json",
)
result.alerts, result.transition_log
```

Optionally pass `DistanceCalibration(known_pixels, known_meters)` to
`VideoCapacityRunner` to include people-per-square-meter density. For accurate
metric density, calibrate on the same approximate ground plane as each zone.
All timestamps are based on the video timeline.
