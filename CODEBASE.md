# Video Crowd Capacity Verification — Codebase Documentation

This document describes every module in the **live_vid_monitor** project: what it does, how the pieces connect, and how the system is intended to function end to end.

---

## Table of Contents

1. [Purpose and Scope](#purpose-and-scope)
2. [High-Level Architecture](#high-level-architecture)
3. [End-to-End Processing Flow](#end-to-end-processing-flow)
4. [Directory Structure](#directory-structure)
5. [Dependencies](#dependencies)
6. [Inference Layer](#inference-layer)
7. [Capacity Verification Layer](#capacity-verification-layer)
8. [Video Runner (Orchestration)](#video-runner-orchestration)
9. [Data and Dataset Utilities](#data-and-dataset-utilities)
10. [Configuration Reference](#configuration-reference)
11. [State Machine Behavior](#state-machine-behavior)
12. [Alerts](#alerts)
13. [Outputs and Artifacts](#outputs-and-artifacts)
14. [Testing Strategy](#testing-strategy)
15. [Usage Examples](#usage-examples)
16. [Extension Points](#extension-points)
17. [Known Limitations](#known-limitations)
18. [Recommended Validation Workflow](#recommended-validation-workflow)

---

## Purpose and Scope

This is a **Python 3.11** project that analyzes **pre-recorded video** to estimate how many people are inside user-defined polygon zones. It applies noise-resistant verification logic before declaring a zone over capacity, then produces operator-facing alerts and audit logs.

### What the system does

- Detects people in video frames using **YOLOv8** (Ultralytics).
- Tracks people across frames using **ByteTrack** (via Ultralytics).
- Assigns each detected person to a polygon zone based on bounding-box centroid.
- Maintains a per-zone **capacity state machine** with smoothing, dwell time, and hysteresis.
- Optionally computes **people per square meter** when a pixel-to-meter calibration is provided.
- Writes an **annotated output video**, **CSV log**, **JSON log**, **alerts**, and a **state transition audit trail**.

### What the system does not do

- **No live streaming** — there is no built-in RTSP, webcam, or GoPro live-feed handler (though the architecture supports adding one).
- **No facial recognition** — only aggregate person counts; no identity persistence beyond short-lived track IDs inside a single run.
- **No automated physical controls** — alerts are informational for human operators only.
- **No multi-camera fusion** — one video source per run.
- **No persistent database** — logs are written to files at the end of a run.

---

## High-Level Architecture

The codebase is organized into four logical layers:

```
┌─────────────────────────────────────────────────────────────────┐
│                     Video Input (file today)                    │
│              video_file_frames() → Iterable[VideoFrame]         │
└────────────────────────────┬────────────────────────────────────┘
                             │
┌────────────────────────────▼────────────────────────────────────┐
│                      VideoCapacityRunner                          │
│  (orchestrates frame loop, annotation, logging, alerts)         │
└─┬──────────────┬──────────────┬──────────────┬──────────────────┘
  │              │              │              │
  ▼              ▼              ▼              ▼
PersonDetector PersonTracker  Zone assign   CapacityVerifier
 (YOLOv8)      (ByteTrack)   (polygons)    (state machines)
                                                  │
                                                  ▼
                                            AlertBuilder
```

### Design principles

| Principle | How it is expressed in code |
|-----------|----------------------------|
| **Separation of I/O and logic** | `PersonDetector` and `PersonTracker` never open video files. `video_file_frames()` is a swappable generator. |
| **Video-time semantics** | All capacity logic uses timestamps from the video timeline (`frame_number / fps`), not wall clock. |
| **Fail-safe verification** | Overcapacity must be **sustained** (dwell) and **smoothed** before verification; low-confidence frames are ignored. |
| **Auditability** | Every state transition is logged with timestamp and reason; per-frame samples are written to CSV/JSON. |
| **Operator-only alerts** | Alerts recommend human assessment; no actuators or access control. |

---

## End-to-End Processing Flow

For each frame in the input video:

1. **Read frame** — `video_file_frames()` yields a `VideoFrame` with image, frame number, timestamp, and FPS.
2. **Sample decision** — If `frame_number % sampling_interval != 0`, skip detection/verification for this frame (but still write to annotated output).
3. **Detect** — `PersonDetector.detect()` runs YOLOv8, class 0 (person) only, above confidence threshold.
4. **Track** — `PersonTracker.track()` runs YOLOv8 + ByteTrack with `persist=True` for cross-frame IDs.
5. **Assign zones** — `assign_detections_to_zones()` maps each track centroid to at most one polygon zone.
6. **Per-zone update** — For each configured zone:
   - Count people whose centroids fall inside the polygon.
   - Compute optional density via `people_per_square_meter()`.
   - Compute frame-level average detection confidence.
   - Call `CapacityVerifier.update()` → `ZoneCapacityMonitor.update()`.
   - Append a sample row to the in-memory log.
   - Ask `AlertBuilder.build_if_due()` whether to emit an alert.
7. **Annotate** — Draw zone polygons, state labels, and person bounding boxes on the frame.
8. **Write frame** — Append to annotated MP4 via `cv2.VideoWriter`.
9. **Finalize** — After all frames: write CSV/JSON logs, return `VideoRunResult`.

```mermaid
flowchart TD
    A[Input Video File] --> B[video_file_frames]
    B --> C{Sampling interval?}
    C -->|Every Nth frame| D[PersonDetector]
    C -->|Skip inference| H[Annotate frame]
    D --> E[PersonTracker]
    E --> F[assign_detections_to_zones]
    F --> G[CapacityVerifier.update per zone]
    G --> G1[ZoneCapacityMonitor state machine]
    G1 --> G2[AlertBuilder.build_if_due]
    G2 --> H
    H --> I[Annotated MP4]
    G --> J[CSV + JSON logs]
    G1 --> K[transition_log in result]
    G2 --> L[alerts in result]
```

---

## Directory Structure

```
live_vid_monitor/
├── capacity/                  # Capacity verification and video orchestration
│   ├── __init__.py
│   ├── alerts.py              # Rate-limited alert generation
│   ├── config.py              # ZoneCapacityConfig dataclass
│   ├── state_machine.py       # Per-zone state machine and smoothing
│   ├── verifier.py            # Multi-zone coordinator
│   └── video_runner.py        # Main pipeline: frames → outputs
├── inference/                 # Computer vision (no video I/O)
│   ├── __init__.py
│   ├── detector.py            # YOLOv8 person detection
│   ├── tracker.py             # ByteTrack person tracking
│   ├── zones.py               # Polygon zones and assignment
│   └── density.py             # Pixel-to-meter density calibration
├── data/                      # Dataset download and video prep
│   ├── __init__.py
│   ├── download_datasets.py   # CLI: download Kaggle validation data
│   └── prepare_video.py       # CLI: stitch image frames → MP4
├── data_sources/              # External data source adapters
│   ├── __init__.py
│   └── kaggle.py              # Kaggle API credential + download helpers
├── tests/
│   ├── test_state_machine.py  # Unit tests for capacity logic (no video)
│   ├── test_prepare_video.py  # Frame stitching tests
│   └── test_kaggle.py         # Kaggle credential helper tests
├── requirements.txt
├── README.md                  # Quick-start and Colab instructions
├── CODEBASE.md                # This document
└── .gitignore
```

---

## Dependencies

From `requirements.txt`:

| Package | Version | Role |
|---------|---------|------|
| `ultralytics` | `>=8.3,<9` | YOLOv8 detection and ByteTrack tracking |
| `opencv-python-headless` | `>=4.10,<5` | Video read/write, image annotation |
| `numpy` | `>=1.26,<3` | Array operations for frames and geometry |
| `shapely` | `>=2.0,<3` | Listed as dependency (zones use custom point-in-polygon) |
| `kaggle` | `>=1.6,<2` | Download validation datasets from Kaggle |

**Runtime model weights:** On first use, Ultralytics downloads `yolov8n.pt` (nano) unless another path is passed to `PersonDetector` / `PersonTracker`.

**Python version:** 3.11 (per README).

---

## Inference Layer

### `inference/detector.py` — PersonDetector

**Purpose:** Run single-frame person detection with no knowledge of video source or zones.

**Key types:**

- `Detection` — frozen dataclass with `bbox` (x1, y1, x2, y2), `confidence`, `class_id` (default 0 = person), and computed `centroid`.
- `PersonDetector` — wraps `ultralytics.YOLO`.

**Behavior:**

- Calls `model.predict(frame, classes=[0], conf=threshold, verbose=False)`.
- Filters to COCO class 0 (person) only.
- Default model: `yolov8n.pt`, default confidence threshold: `0.4`.
- Returns `list[Detection]`; empty list if no boxes.

**Important:** Detection is used only to compute **frame-level average confidence** in the runner. Zone counts come from the **tracker**, not raw detections.

---

### `inference/tracker.py` — PersonTracker

**Purpose:** Maintain short-lived track IDs across frames using ByteTrack.

**Key types:**

- `TrackedPerson` — extends `Detection` with optional `track_id`.
- `PersonTracker` — wraps `ultralytics.YOLO` with `.track()`.

**Behavior:**

- Calls `model.track(frame, persist=True, classes=[0], conf=threshold, tracker="bytetrack.yaml")`.
- `persist=True` keeps tracker state across frames within one run.
- Track IDs are **never persisted externally** (by design — no identity database).
- Returns `list[TrackedPerson]`; `track_id` may be `None` if tracking fails for a box.

---

### `inference/zones.py` — Zone definitions and assignment

**Purpose:** Define polygonal regions in pixel coordinates and assign detections by centroid.

**Key types:**

- `Zone` — `zone_id: str` and `polygon: tuple[Point, ...]` (minimum 3 vertices).
- `Point` — `tuple[float, float]`.

**Functions:**

| Function | Description |
|----------|-------------|
| `point_in_polygon(point, polygon)` | Ray-casting with boundary detection; returns `True` if inside or on edge. |
| `zone_for_point(point, zones)` | Returns first matching `zone_id` or `None`. Zones are checked in definition order; **first match wins** (no overlap resolution). |
| `assign_detections_to_zones(detections, zones)` | Returns `dict[zone_id, list[Detection]]` with empty lists for zones with no people. |

**Assignment rule:** A person is counted in a zone if the **centroid** of their bounding box lies inside the polygon. Partial overlap without centroid inside does not count.

---

### `inference/density.py` — Metric density (optional)

**Purpose:** Convert pixel polygon area to square meters and compute people/m².

**Key types:**

- `DistanceCalibration` — `known_distance_pixels` and `known_distance_meters` for a single measured scene distance on the ground plane.

**Functions:**

| Function | Description |
|----------|-------------|
| `meters_per_pixel` (property) | `known_distance_meters / known_distance_pixels` |
| `polygon_area_pixels(polygon)` | Shoelace formula for polygon area in pixels² |
| `zone_area_square_meters(zone, calibration)` | Pixel area × (meters/pixel)² |
| `people_per_square_meter(count, zone, calibration)` | `count / zone_area_square_meters` |

**Assumption:** Calibration is valid for a **planar ground plane** at roughly the same depth as the zone. Accuracy degrades with steep camera angles or uneven terrain.

---

## Capacity Verification Layer

### `capacity/config.py` — ZoneCapacityConfig

Immutable configuration for one zone's capacity rules. See [Configuration Reference](#configuration-reference) for all fields and validation rules.

---

### `capacity/state_machine.py` — ZoneCapacityMonitor

**Purpose:** Convert noisy per-frame counts into stable capacity states using rolling averages, confidence weighting, dwell time, and hysteresis.

**States (`CapacityState` enum):**

| State | Meaning |
|-------|---------|
| `NORMAL` | Below watch threshold |
| `WATCH` | Between watch threshold and full capacity |
| `OVER_CAPACITY_PENDING` | At or above capacity, waiting for dwell confirmation |
| `OVER_CAPACITY_VERIFIED` | Over capacity sustained for `min_dwell_seconds` |
| `RECOVERING` | Dropped below clear threshold after verified overcapacity |

**Key internal data:**

- `_samples` — deque of `CapacitySample(timestamp, raw_count, confidence, density)` within smoothing window.
- `smoothed_count`, `smoothed_density`, `smoothed_confidence` — recomputed after each update.
- `_pending_since` — timestamp when pending state began.
- `_verified_at` — timestamp when verification completed.
- `_transitions` — audit log of `StateTransition` records.

**Update algorithm (`update(timestamp, raw_count, confidence, density)`):**

1. Validate inputs (non-negative counts/density, confidence in [0,1], monotonic timestamps).
2. If `confidence < confidence_floor`: expire old samples, refresh smoothing, **return current state unchanged** (frame does not trigger or clear alerts).
3. Append sample, expire samples older than `smoothing_window_seconds`.
4. Recompute confidence-weighted smoothed count and density.
5. Advance state machine based on capacity ratio.

**Capacity ratio:**

```
ratio = max(
    smoothed_count / max_count,
    smoothed_density / max_density   # only if max_density and smoothed_density are set
)
```

**State transitions (summary):**

- `NORMAL` → `WATCH` when ratio ≥ `watch_threshold_pct` but < 1.0
- `NORMAL` or `WATCH` → `OVER_CAPACITY_PENDING` when ratio ≥ 1.0
- `OVER_CAPACITY_PENDING` → `OVER_CAPACITY_VERIFIED` when pending for ≥ `min_dwell_seconds`
- `OVER_CAPACITY_PENDING` → `NORMAL` or `WATCH` if ratio drops below 1.0 before dwell completes
- `OVER_CAPACITY_VERIFIED` → `RECOVERING` when ratio < `clear_threshold_pct`
- `RECOVERING` → `NORMAL` when ratio leaves watch band; or → `OVER_CAPACITY_PENDING` if ratio ≥ 1.0 again

**Hysteresis:** `clear_threshold_pct` (default 0.90) is below full capacity (1.0), so brief dips near the limit do not immediately clear a verified overcapacity condition.

---

### `capacity/verifier.py` — CapacityVerifier

**Purpose:** Thin coordinator for multiple `ZoneCapacityMonitor` instances.

- `__init__(zone_configs)` — builds one monitor per `ZoneCapacityConfig.zone_id`.
- `update(zone_id, timestamp, raw_count, confidence, density)` — delegates to the named monitor.
- `check_all()` — returns list of zone IDs currently in `OVER_CAPACITY_VERIFIED`.

---

### `capacity/alerts.py` — AlertBuilder

**Purpose:** Emit structured alerts only when overcapacity is **verified**, with rate limiting.

**Key types:**

- `CapacityAlert` — frozen dataclass with zone metadata, counts, percentages, confidence, recommended action, and `alert_kind` (`"initial"` or `"escalation"`).
- `AlertBuilder` — default `realert_interval_seconds=60.0`.

**`build_if_due(zone_id, monitor, timestamp)`:**

Returns `None` unless:

1. Monitor state is `OVER_CAPACITY_VERIFIED`.
2. `verified_at` and `smoothed_count` are available.
3. At least `realert_interval_seconds` have passed since the last alert for this zone (or no prior alert).

**Recommended action (fixed string):** `"Notify the human crowd-safety operator to assess this zone."`

---

## Video Runner (Orchestration)

### `capacity/video_runner.py`

This is the **main integration point** for running the full pipeline.

#### Data types

**`VideoFrame`** (frozen):

| Field | Type | Description |
|-------|------|-------------|
| `image` | `np.ndarray` | BGR frame (OpenCV convention) |
| `frame_number` | `int` | Zero-based index |
| `timestamp` | `float` | Seconds on video timeline |
| `fps` | `float` | Source frames per second |

**`VideoRunnerConfig`** (frozen):

| Field | Default | Description |
|-------|---------|-------------|
| `sampling_interval` | `1` | Process every Nth frame for detection/verification |
| `output_fps` | `None` | Override annotated video FPS; defaults to source FPS |

Factory methods:

- `VideoRunnerConfig.full_mode()` — `sampling_interval=1` (every frame).
- `VideoRunnerConfig.fast_mode(every_nth_frame=4)` — process every 4th frame for inference; still writes every frame to output.

**`VideoRunResult`** (frozen):

| Field | Description |
|-------|-------------|
| `annotated_video_path` | Path to output MP4 |
| `csv_log_path` | Per-sample CSV log |
| `json_log_path` | Same data as JSON |
| `alerts` | Tuple of `CapacityAlert` emitted during run |
| `transition_log` | Per-zone list of state transitions |

#### Frame source

**`video_file_frames(video_path)`** — generator that:

1. Opens path with `cv2.VideoCapture`.
2. Reads FPS; raises if FPS ≤ 0.
3. Yields `VideoFrame` until read fails.
4. Always releases capture in `finally`.

Comment in source: *"replace this source for future RTSP use"* — this is the intended extension point for live cameras.

#### VideoCapacityRunner

**Constructor dependencies:**

| Parameter | Required | Description |
|-----------|----------|-------------|
| `detector` | Yes | `PersonDetector` instance |
| `tracker` | Yes | `PersonTracker` instance |
| `zones` | Yes | Iterable of `Zone` |
| `verifier` | Yes | `CapacityVerifier` with matching zone IDs |
| `calibration` | No | `DistanceCalibration` for density |
| `alert_builder` | No | Defaults to `AlertBuilder()` |
| `config` | No | Defaults to `full_mode()` |

**Validation:** Raises if any `Zone.zone_id` lacks a corresponding entry in `verifier.monitors`.

**Methods:**

- `run_file(video_path, annotated_path, csv_path, json_path)` — wraps `video_file_frames()`.
- `run_frames(frames, annotated_path, csv_path, json_path)` — accepts any `Iterable[VideoFrame]` (live stream adapter would call this).

**Annotation (`_annotate`):**

- Draws zone polygon in yellow `(0, 220, 255)` BGR.
- Labels each zone: `{zone_id}: {STATE} {smoothed_count}/{max_count}`.
- Draws green bounding boxes and `person {track_id}` labels for tracks.

**Logging (`_write_logs`):**

CSV/JSON columns: `timestamp`, `zone_id`, `raw_count`, `density`, `frame_confidence_avg`, `state`.

---

## Data and Dataset Utilities

### `data/prepare_video.py`

Converts a folder of still images into an MP4 for `VideoCapacityRunner`.

**Supported extensions:** `.bmp`, `.jpeg`, `.jpg`, `.png`, `.tif`, `.tiff`

**`find_frame_files(directory)`** — natural sort (e.g. `frame_1`, `frame_2`, `frame_10`).

**`stitch_frames_to_mp4(directory, output_path, fps=30.0)`:**

- Validates all frames share dimensions with the first frame.
- Writes MP4 with `mp4v` fourcc.
- Returns output `Path`.

**CLI:**

```bash
python data/prepare_video.py <frame_directory> <output.mp4> [--fps 30]
```

---

### `data/download_datasets.py`

Downloads Kaggle validation datasets for benchmarking.

| Dataset key | Kaggle reference | Default output |
|-------------|------------------|----------------|
| `mall` | `chaozhuang/mall-dataset` | `/content/data/mall` |
| `ucsd` | `vael1kokach/ucsdpeds` | `/content/data/ucsd` |

**Credentials:**

- **Colab:** `KAGGLE_USERNAME` and `KAGGLE_KEY` from notebook Secrets.
- **Elsewhere:** Same names as environment variables.
- Credentials are set in-process only; never written to disk.

**CLI:**

```bash
python data/download_datasets.py [--output-directory PATH] [--dataset mall] [--dataset ucsd] [--overwrite]
```

---

### `data_sources/kaggle.py`

Low-level Kaggle helpers:

- `KaggleDataset(reference, output_directory)` — validates `owner/dataset` format.
- `configure_kaggle_credentials(username, api_key)` — sets `os.environ` for current process.
- `configure_kaggle_from_colab_secrets()` — Colab-specific loader.
- `download_kaggle_dataset(dataset, overwrite=False)` — skips download if directory already has files (unless `overwrite`).

---

## Configuration Reference

### ZoneCapacityConfig fields

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `zone_id` | `str` | required | Unique zone identifier; must match `Zone.zone_id` |
| `max_count` | `int` | required | Maximum allowed people (must be > 0) |
| `max_density` | `float \| None` | `None` | Optional max people/m²; used in ratio if set |
| `watch_threshold_pct` | `float` | `0.85` | Ratio to enter WATCH (0 < x < 1) |
| `clear_threshold_pct` | `float` | `0.90` | Ratio to leave VERIFIED for RECOVERING |
| `min_dwell_seconds` | `float` | `20.0` | Seconds over capacity before VERIFIED |
| `smoothing_window_seconds` | `float` | `10.0` | Rolling window for weighted averages |
| `confidence_floor` | `float` | `0.40` | Frames below this confidence are ignored |

### Validation rules (enforced in `__post_init__`)

- `clear_threshold_pct` must be ≥ `watch_threshold_pct`.
- `clear_threshold_pct` must be < 1.0.
- Dwell and smoothing windows must be positive.
- `confidence_floor` must be in [0, 1].

### Zone polygon configuration

Zones are defined in **pixel coordinates** of the input video resolution. If the video is scaled or cropped before processing, polygons must be defined in that same coordinate system.

Example:

```python
Zone("gate-a", ((100, 100), (600, 100), (600, 500), (100, 500)))
```

Vertices are connected in order; the polygon is closed implicitly.

---

## State Machine Behavior

### Visual state diagram

```mermaid
stateDiagram-v2
    [*] --> NORMAL
    NORMAL --> WATCH: ratio >= watch_threshold
    WATCH --> NORMAL: ratio < watch_threshold
    WATCH --> OVER_CAPACITY_PENDING: ratio >= 1.0
    NORMAL --> OVER_CAPACITY_PENDING: ratio >= 1.0
    OVER_CAPACITY_PENDING --> OVER_CAPACITY_VERIFIED: sustained >= min_dwell
    OVER_CAPACITY_PENDING --> WATCH: ratio < 1.0 (still in watch band)
    OVER_CAPACITY_PENDING --> NORMAL: ratio < watch_threshold
    OVER_CAPACITY_VERIFIED --> RECOVERING: ratio < clear_threshold
    RECOVERING --> NORMAL: ratio < watch_threshold
    RECOVERING --> OVER_CAPACITY_PENDING: ratio >= 1.0
```

### Behaviors verified by unit tests

| Scenario | Expected behavior |
|----------|-------------------|
| Single-frame spike to over capacity | Does **not** reach VERIFIED without dwell |
| Sustained over capacity | VERIFIED only after full `min_dwell_seconds` |
| Threshold flicker near limit | VERIFIED state does not flap on small oscillations |
| Low-confidence frame during VERIFIED | State unchanged; low confidence neither triggers nor clears |
| Low-confidence-only high counts | Never leaves NORMAL |
| Mixed confidence weighting | Uncertain samples contribute less to smoothed count |
| Recovery | Must drop below `clear_threshold_pct`, not just below 1.0 |

---

## Alerts

Alerts fire only in `OVER_CAPACITY_VERIFIED` state.

**CapacityAlert fields:**

| Field | Description |
|-------|-------------|
| `zone_id` | Zone identifier |
| `verified_at` | Video timestamp when verification occurred |
| `current_count` | Smoothed count at alert time |
| `capacity_limit` | Configured `max_count` |
| `overcapacity_pct` | `(smoothed_count / max_count - 1) * 100` |
| `sustained_duration_sec` | `timestamp - verified_at` |
| `confidence_score` | Smoothed confidence |
| `recommended_action` | Fixed operator guidance string |
| `alert_kind` | `"initial"` or `"escalation"` |

`to_payload()` returns a JSON-serializable dict via `dataclasses.asdict`.

---

## Outputs and Artifacts

After `run_file()` or `run_frames()`:

### 1. Annotated video (MP4)

- Every input frame is written (including frames skipped for inference).
- Overlays: zone polygons, state/count labels, person boxes.
- Codec: `mp4v`; FPS from source or `output_fps` override.

### 2. CSV log

One row per **sampled** frame per zone (when inference runs):

```
timestamp, zone_id, raw_count, density, frame_confidence_avg, state
```

### 3. JSON log

Same content as CSV, array of objects.

### 4. Return value (`VideoRunResult`)

- `alerts` — all alerts emitted during the run.
- `transition_log` — dict keyed by `zone_id`, each value a list of `{timestamp, previous_state, current_state, reason}`.

---

## Testing Strategy

Tests live under `tests/` and use `unittest`.

### `test_state_machine.py` (run first)

Pure unit tests for `ZoneCapacityMonitor` with hand-crafted `(timestamp, raw_count, confidence)` sequences. **No video or ML models required.** Covers dwell, hysteresis, confidence floor, and weighting.

### `test_prepare_video.py`

Creates temporary PNG frames, verifies natural sort order, stitches to MP4, checks frame count and FPS with OpenCV.

### `test_kaggle.py`

Mocks environment for credential configuration; validates `KaggleDataset` reference format.

### Recommended manual validation (from README)

1. Unit tests for state machine.
2. End-to-end on **Mall Dataset** — compare counts to head-count annotations.
3. **UCSD Pedestrian Dataset** — gradual density changes.
4. Stock footage (Pexels/Pixabay) — visual check of boxes and zones.
5. Self-filmed clip with known ground-truth count (5–10 people).

---

## Usage Examples

### Minimal end-to-end run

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
    config=VideoRunnerConfig.fast_mode(4),
)
result = runner.run_file(
    "/path/to/input.mp4",
    "/path/to/annotated.mp4",
    "/path/to/capacity_samples.csv",
    "/path/to/capacity_samples.json",
)
print(result.alerts)
print(result.transition_log)
```

### With density calibration

```python
from inference.density import DistanceCalibration

calibration = DistanceCalibration(known_distance_pixels=200.0, known_distance_meters=5.0)  # 200 px = 5 m in scene
runner = VideoCapacityRunner(
    PersonDetector("yolov8n.pt"),
    PersonTracker("yolov8n.pt"),
    zones,
    CapacityVerifier([
        ZoneCapacityConfig("gate-a", max_count=20, max_density=4.0),
    ]),
    calibration=calibration,
)
```

### Prepare UCSD frames for the runner

```bash
python data/prepare_video.py /content/data/ucsd/frames /content/data/ucsd.mp4 --fps 10
```

### Colab setup

```python
!pip install -q -r requirements.txt
!python data/download_datasets.py
```

---

## Extension Points

### 1. Live video / GoPro / RTSP

Implement a generator yielding `VideoFrame` objects and call `run_frames()` instead of `run_file()`:

```python
def live_frames(source: str):
    capture = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    frame_number = 0
    try:
        while True:
            ok, image = capture.read()
            if not ok:
                break
            yield VideoFrame(image, frame_number, frame_number / fps, fps)
            frame_number += 1
    finally:
        capture.release()

runner.run_frames(live_frames("rtsp://..."), ...)
```

**Recorded GoPro MP4 files work today** via `run_file()` with no changes.

### 2. Custom alert delivery

Pass a configured `AlertBuilder(realert_interval_seconds=...)` or post-process `result.alerts` / `alert.to_payload()` for webhooks, SMS gateways, etc.

### 3. Additional zones or capacity rules

Add more `Zone` + `ZoneCapacityConfig` pairs with matching `zone_id` values.

### 4. Different YOLO weights

Pass model path to both `PersonDetector` and `PersonTracker` (e.g. `yolov8s.pt` for higher accuracy, slower inference).

### 5. Alternate frame sources

Any iterable producing `VideoFrame` with monotonic timestamps is valid: HDMI capture, USB webcam, pre-decoded frame buffers, etc.

---

## Known Limitations

| Limitation | Impact |
|------------|--------|
| File-based input only (built-in) | No live monitoring without custom frame source |
| Centroid-based zone assignment | People straddling zone edges may be misclassified |
| Single distance calibration | Density assumes flat ground; wide-angle lenses distort edges |
| First-zone-wins on overlap | Overlapping polygons: earlier zone in list gets the person |
| Detector + tracker run separate YOLO models | Two model loads/inferences per sampled frame (performance cost) |
| ByteTrack IDs not stable across runs | No cross-video identity or re-identification |
| `mp4v` codec | May have compatibility issues on some players; fine for validation |
| No GPU configuration in code | Ultralytics uses available CUDA/MPS automatically if installed |
| Timestamps must be monotonic | Live adapters must not yield decreasing timestamps |

---

## Recommended Validation Workflow

```
1. pip install -r requirements.txt
2. python -m unittest tests/test_state_machine.py -v
3. python -m unittest discover tests -v
4. Download or provide test video
5. Define zones in pixel coords (inspect first frame for coordinates)
6. Run VideoCapacityRunner with fast_mode for iteration
7. Review annotated MP4, CSV, transition_log
8. Tune max_count, thresholds, dwell, and sampling_interval
9. Re-run with full_mode for final validation
```

---

## Quick Reference: Module Responsibilities

| Module | Single responsibility |
|--------|----------------------|
| `PersonDetector` | YOLO person boxes + confidence |
| `PersonTracker` | YOLO + ByteTrack IDs |
| `Zone` / `assign_detections_to_zones` | Spatial assignment |
| `DistanceCalibration` / `people_per_square_meter` | Optional metric density |
| `ZoneCapacityConfig` | Per-zone thresholds and timing |
| `ZoneCapacityMonitor` | Smoothing + state machine |
| `CapacityVerifier` | Multi-zone facade |
| `AlertBuilder` | Rate-limited verified alerts |
| `video_file_frames` | File → `VideoFrame` stream |
| `VideoCapacityRunner` | Full pipeline orchestration |
| `prepare_video.py` | Image sequence → MP4 |
| `download_datasets.py` / `kaggle.py` | Validation data acquisition |

---

*This document reflects the codebase as of the initial project structure. Update it when adding live streaming, new zone logic, or deployment integrations.*
