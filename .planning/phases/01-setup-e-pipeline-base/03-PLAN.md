---
id: 03
phase: 1
title: Output Production — Video Writer + JSON Report
wave: 2
depends_on: [02]
autonomous: true
requirements: [REQ-03, REQ-05]
objectives:
  - Write processed video to output file
  - Generate JSON summary report with metrics
  - Polish pipeline error handling
  - Final integration testing
---

## Objective

Complete the Walking Skeleton by adding video output and summary report. After this plan, the user gets a processed video file + JSON metrics alongside the live display.

## Tasks

### Task 03-01: Video Writer
<read_first>
- src/car_tracking/pipeline/__init__.py
- src/car_tracking/pipeline/video.py
- src/car_tracking/utils/config.py
</read_first>

<action>
Create `src/car_tracking/pipeline/writer.py`:

```python
import cv2
import logging
from pathlib import Path

logger = logging.getLogger("car_tracking")

FOURCC_MAP = {
    "mp4": cv2.VideoWriter_fourcc(*"mp4v"),
    "avi": cv2.VideoWriter_fourcc(*"XVID"),
    "mov": cv2.VideoWriter_fourcc(*"mp4v"),
}

class VideoWriter:
    def __init__(self, output_dir: str, filename: str, fps: float, frame_size, fmt: str = "mp4"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.filename = f"{Path(filename).stem}_processed.{fmt}"
        self.path = self.output_dir / self.filename

        fourcc = FOURCC_MAP.get(fmt, FOURCC_MAP["mp4"])
        self.writer = cv2.VideoWriter(str(self.path), fourcc, fps, frame_size)
        if not self.writer.isOpened():
            raise RuntimeError(f"Failed to create VideoWriter: {self.path}")
        logger.info(f"VideoWriter opened: {self.path}")

    def write(self, frame):
        self.writer.write(frame)

    def release(self):
        self.writer.release()
        logger.info(f"VideoWriter saved: {self.path}")
        return self.path
```

Export `VideoWriter` from `src/car_tracking/pipeline/__init__.py`.
</action>

<acceptance_criteria>
- `python -c "from car_tracking.pipeline.writer import VideoWriter; import numpy as np; w = VideoWriter('data/outputs', 'test.mp4', 30, (640, 480)); w.write(np.zeros((480, 640, 3), dtype=np.uint8)); p = w.release(); print(p.exists())"` prints "True"
- Output file plays correctly in media player
</acceptance_criteria>

---

### Task 03-02: JSON Summary Report
<read_first>
- src/car_tracking/utils/__init__.py
</read_first>

<action>
Create `src/car_tracking/utils/report.py`:

```python
import json
import logging
from pathlib import Path
from datetime import datetime

logger = logging.getLogger("car_tracking")

class PipelineReport:
    def __init__(self, video_path: str):
        self.video_path = Path(video_path).name
        self.timestamp = datetime.now().isoformat()
        self.total_frames = 0
        self.processed_frames = 0
        self.fps = 0.0
        self.avg_inference_ms = 0.0
        self.vehicle_counts = []
        self.video_duration_s = 0.0
        self.output_path = ""

    def to_dict(self):
        avg_count = sum(self.vehicle_counts) / len(self.vehicle_counts) if self.vehicle_counts else 0
        return {
            "video": self.video_path,
            "timestamp": self.timestamp,
            "total_frames": self.total_frames,
            "processed_frames": self.processed_frames,
            "fps": round(self.fps, 2),
            "avg_inference_ms": round(self.avg_inference_ms, 2),
            "avg_vehicle_count": round(avg_count, 1),
            "max_vehicle_count": max(self.vehicle_counts) if self.vehicle_counts else 0,
            "video_duration_s": round(self.video_duration_s, 2),
            "output_path": self.output_path,
        }

    def save(self, output_dir: str) -> Path:
        path = Path(output_dir) / f"{Path(self.video_path).stem}_report.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
        logger.info(f"Report saved: {path}")
        return path
```

Export `PipelineReport` from `src/car_tracking/utils/__init__.py`.
</action>

<acceptance_criteria>
- `python -c "from car_tracking.utils.report import PipelineReport; r = PipelineReport('test.mp4'); r.processed_frames = 100; r.vehicle_counts = [5, 3, 8]; d = r.to_dict(); print(d['avg_vehicle_count'])"` prints "5.3"
- `r.save('data/outputs')` creates a valid JSON file
</acceptance_criteria>

---

### Task 03-03: Full Pipeline Integration
<read_first>
- src/car_tracking/cli.py
- src/car_tracking/pipeline/writer.py
- src/car_tracking/utils/report.py
</read_first>

<action>
Update `src/car_tracking/cli.py` to integrate video writer and report:

```python
from .pipeline.writer import VideoWriter
from .utils.report import PipelineReport
import time

def main():
    args = parse_args()
    logger = setup_logging(args.log)
    config = load_config(args.config)
    # ... (existing CLI override logic) ...

    reader = VideoReader(config)
    model = SegmentationModel(
        encoder="resnet50",
        input_size=config.model.input_size,
        device=config.model.device,
    )

    # Get frame size from first frame for writer
    _, first_frame = next(reader.read())
    h, w = first_frame.shape[:2]

    writer = VideoWriter(
        output_dir=config.output.dir,
        filename=Path(config.video.path).name,
        fps=reader.fps / config.video.skip,
        frame_size=(w, h),
    )
    report = PipelineReport(config.video.path)
    report.total_frames = reader.total_frames

    pbar = tqdm(total=reader.total_frames, desc="Processing", unit="frame")
    inference_times = []

    for frame_idx, frame in reader.read():
        t0 = time.perf_counter()
        mask = model.predict(frame)
        inference_times.append((time.perf_counter() - t0) * 1000)

        overlaid = apply_mask_overlay(frame, mask)
        vehicle_count = count_vehicles(mask)
        report.vehicle_counts.append(vehicle_count)
        display_frame = draw_counter(overlaid, vehicle_count)

        writer.write(display_frame)
        result = show_frame("Car Tracking", display_frame)
        if result == "quit":
            break

        pbar.update(config.video.skip)

    pbar.close()
    reader.release()
    writer.release()
    output_path = writer.path

    report.processed_frames = len(report.vehicle_counts)
    report.avg_inference_ms = sum(inference_times) / len(inference_times) if inference_times else 0
    report.fps = report.processed_frames / (sum(inference_times) / 1000) if inference_times else 0
    report.video_duration_s = reader.total_frames / reader.fps if reader.fps else 0
    report.output_path = str(output_path)
    report.save(config.output.dir)

    cv2.destroyAllWindows()
    logger.info(f"Pipeline complete — processed {report.processed_frames} frames, avg {report.avg_inference_ms:.1f}ms/frame")
    print(f"\n✓ Output: {output_path}")
    print(f"✓ Report: {Path(config.output.dir) / f'{Path(config.video.path).stem}_report.json'}")
```

Add `import time` at top of cli.py.
</action>

<acceptance_criteria>
- `python -c "from car_tracking.cli import main; print('ok')"` runs without ImportError
- Pipeline correctly wires: reader → model → overlay → writer → display → report
- Pipeline doesn't crash on KeyboardInterrupt (Ctrl+C handled gracefully)
</acceptance_criteria>

---

### Task 03-04: Pipeline Tests
<read_first>
- tests/conftest.py
- src/car_tracking/pipeline/video.py
- src/car_tracking/segmentation/model.py
- src/car_tracking/segmentation/overlay.py
- src/car_tracking/utils/report.py
</read_first>

<action>
Create `tests/test_pipeline.py`:

```python
import pytest
import numpy as np
import cv2
from pathlib import Path

class TestVideoReader:
    def test_config_loading(self):
        from car_tracking.utils.config import load_config
        cfg = load_config("configs/default.yaml")
        assert cfg.video.skip == 1
        assert "car" in cfg.model.classes

    def test_report_generation(self):
        from car_tracking.utils.report import PipelineReport
        r = PipelineReport("test.mp4")
        r.processed_frames = 50
        r.vehicle_counts = [3, 5, 7, 2]
        d = r.to_dict()
        assert d["processed_frames"] == 50
        assert d["avg_vehicle_count"] == 4.25

    def test_count_vehicles_empty(self):
        from car_tracking.segmentation.overlay import count_vehicles
        mask = np.zeros((100, 100), dtype=np.float32)
        assert count_vehicles(mask, min_area=10) == 0

    def test_count_vehicles_one(self):
        from car_tracking.segmentation.overlay import count_vehicles
        mask = np.zeros((100, 100), dtype=np.float32)
        mask[20:40, 20:40] = 1.0
        assert count_vehicles(mask, min_area=10) == 1

    def test_mask_overlay_shape(self):
        from car_tracking.segmentation.overlay import apply_mask_overlay
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        mask = np.random.rand(100, 100).astype(np.float32)
        result = apply_mask_overlay(frame, mask)
        assert result.shape == frame.shape

    def test_counter_styled(self):
        from car_tracking.segmentation.overlay import draw_counter
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        result = draw_counter(frame, 5)
        assert result.shape == frame.shape
```

Create `tests/conftest.py`:
```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
```
</action>

<acceptance_criteria>
- `pytest tests/ -x -v` passes all 6 tests
- No segmentation tests require GPU (all unit tests run on CPU)
</acceptance_criteria>

---

## Verification Criteria

- [ ] `car-tracking --video data/inputs/traffic.mp4` runs end-to-end
- [ ] Output video file is created and playable
- [ ] JSON report contains all expected fields
- [ ] Pipeline handles Ctrl+C gracefully (resources released)
- [ ] Error on missing video file shows clear message
- [ ] `pytest tests/ -x -v` passes all tests

## Must Haves

- [ ] VideoWriter creates playable output file
- [ ] PipelineReport generates valid JSON with metrics
- [ ] Tests pass for all utility functions
- [ ] Full pipeline runs without unhandled exceptions
