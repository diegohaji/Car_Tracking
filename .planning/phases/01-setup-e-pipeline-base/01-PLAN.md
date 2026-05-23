---
id: 01
phase: 1
title: Walking Skeleton Core — Scaffold + CLI + Video Pipeline
wave: 1
depends_on: []
autonomous: true
requirements: [REQ-01, REQ-02, REQ-04, REQ-05]
objectives:
  - Create project scaffold with pyproject.toml and src/ layout
  - Implement configuration system (YAML + argparse)
  - Implement video reader with frame skipping and display
  - Implement logging system
  - Establish CLI entry point
---

## Objective

Prove the full stack works: user runs `python run.py --video data/inputs/traffic.mp4` and sees video frames displayed with pipeline metadata in console. All infrastructure is in place for segmentation and output slices.

## Tasks

### Task 01-01: Project Scaffold
<read_first>
- (new project — no existing files)
</read_first>

<action>
Create the following directory structure and files:

```
pyproject.toml          # Build config with [project] name="car_tracking", dynamic version, deps
src/
  car_tracking/
    __init__.py
    pipeline/
      __init__.py
    segmentation/
      __init__.py
    tracking/
      __init__.py
    analysis/
      __init__.py
    utils/
      __init__.py
configs/
  default.yaml           # Default pipeline config
data/
  inputs/
  outputs/
models/
notebooks/
tests/
  __init__.py
  conftest.py
```

pyproject.toml contents:
- name = "car-tracking"
- version = "0.1.0"
- requires-python = ">=3.10"
- dependencies: torch>=2.0.0, opencv-python>=4.8.0, segmentation-models-pytorch>=0.3.0, pyyaml>=6.0, tqdm>=4.65.0
- [project.scripts] entry point: car-tracking = "car_tracking.cli:main"

Root __init__.py at src/car_tracking/ should export version string.
</action>

<acceptance_criteria>
- `ls src/car_tracking/pipeline/__init__.py` exists
- `ls src/car_tracking/segmentation/__init__.py` exists
- `ls src/car_tracking/utils/__init__.py` exists
- `ls configs/default.yaml` exists
- `pip install -e .` exits 0
- `python -c "import car_tracking; print(car_tracking.__version__)"` prints "0.1.0"
</acceptance_criteria>

---

### Task 01-02: Configuration System
<read_first>
- configs/default.yaml (created in Task 01-01)
- src/car_tracking/utils/__init__.py
</read_first>

<action>
Create `src/car_tracking/utils/config.py`:

```python
import yaml
from dataclasses import dataclass, field
from typing import Optional

@dataclass
class VideoConfig:
    path: str = ""
    skip: int = 1
    resize: Optional[int] = None

@dataclass
class ModelConfig:
    path: str = ""
    device: str = "auto"
    input_size: int = 512
    classes: list = field(default_factory=lambda: ["car"])

@dataclass
class OutputConfig:
    dir: str = "data/outputs"
    format: str = "mp4"
    log: bool = True

@dataclass
class PipelineConfig:
    on_error: str = "abort"

@dataclass
class AppConfig:
    video: VideoConfig = field(default_factory=VideoConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    pipeline: PipelineConfig = field(default_factory=PipelineConfig)


def load_config(path: str = "configs/default.yaml") -> AppConfig:
    with open(path) as f:
        data = yaml.safe_load(f)
    return AppConfig(**data)

def save_config(config: AppConfig, path: str) -> None:
    import dataclasses
    with open(path, "w") as f:
        yaml.dump(dataclasses.asdict(config), f, default_flow_style=False)
```

Export `load_config`, `save_config`, `AppConfig` in `src/car_tracking/utils/__init__.py`.

Create `configs/default.yaml`:
```yaml
video:
  path: ""
  skip: 1
  resize: null
model:
  path: ""
  device: auto
  input_size: 512
  classes:
    - car
output:
  dir: data/outputs
  format: mp4
  log: true
pipeline:
  on_error: abort
```
</action>

<acceptance_criteria>
- `python -c "from car_tracking.utils.config import load_config; c = load_config(); print(c.video.skip)"` prints "1"
- `python -c "from car_tracking.utils.config import AppConfig; print(AppConfig())"` runs without error
- `configs/default.yaml` contains all 4 sections: video, model, output, pipeline
</acceptance_criteria>

---

### Task 01-03: Logging System
<read_first>
- src/car_tracking/utils/__init__.py
</read_first>

<action>
Create `src/car_tracking/utils/logging.py`:

```python
import logging
import sys
from pathlib import Path

def setup_logging(log_file: str = "pipeline.log", console_level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger("car_tracking")
    logger.setLevel(logging.DEBUG)

    formatter = logging.Formatter("%(asctime)s | %(levelname)-8s | %(message)s", datefmt="%H:%M:%S")

    fh = logging.FileHandler(log_file)
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(console_level)
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    return logger
```

Export `setup_logging` from `src/car_tracking/utils/__init__.py`.
</action>

<acceptance_criteria>
- `python -c "from car_tracking.utils.logging import setup_logging; l = setup_logging('test.log'); l.info('ok'); print(open('test.log').read())"` contains "ok"
</acceptance_criteria>

---

### Task 01-04: Video Reader
<read_first>
- src/car_tracking/utils/config.py
- src/car_tracking/pipeline/__init__.py
</read_first>

<action>
Create `src/car_tracking/pipeline/video.py`:

```python
import cv2
import logging
from pathlib import Path
from ..utils.config import AppConfig

logger = logging.getLogger("car_tracking")

class VideoReader:
    def __init__(self, config: AppConfig):
        self.path = Path(config.video.path)
        self.skip = config.video.skip
        self.cap = cv2.VideoCapture(str(self.path))
        if not self.cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {self.path}")
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.frame_idx = 0
        logger.info(f"Opened {self.path.name}: {self.total_frames} frames @ {self.fps:.2f} FPS")

    def read(self):
        while True:
            ret, frame = self.cap.read()
            if not ret:
                return None, None
            self.frame_idx += 1
            if (self.frame_idx - 1) % self.skip == 0:
                yield self.frame_idx, frame
            else:
                continue

    def release(self):
        self.cap.release()
        logger.info("VideoReader released")
```

Create `src/car_tracking/pipeline/display.py`:

```python
import cv2

PAUSED = False

def show_frame(title: str, frame) -> str:
    global PAUSED
    cv2.imshow(title, frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord(" "):
        PAUSED = not PAUSED
        while PAUSED:
            key2 = cv2.waitKey(100) & 0xFF
            if key2 != 255:
                PAUSED = False
    elif key == ord("q") or key == 27:
        return "quit"
    return "continue"
```

Export both classes from `src/car_tracking/pipeline/__init__.py`.
</action>

<acceptance_criteria>
- `python -c "from car_tracking.pipeline.video import VideoReader; print('ok')"` prints "ok"
- `python -c "from car_tracking.pipeline.display import show_frame; print('ok')"` prints "ok"
</acceptance_criteria>

---

### Task 01-05: CLI Entry Point
<read_first>
- src/car_tracking/utils/config.py
- src/car_tracking/utils/logging.py
- src/car_tracking/pipeline/video.py
- src/car_tracking/pipeline/display.py
</read_first>

<action>
Create `src/car_tracking/cli.py`:

```python
import argparse
import sys
from pathlib import Path
from .utils.config import load_config, AppConfig
from .utils.logging import setup_logging
from .pipeline.video import VideoReader
from .pipeline.display import show_frame

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Car Tracking — Vehicle Segmentation Pipeline")
    parser.add_argument("--video", "-v", type=str, help="Path to input video file")
    parser.add_argument("--config", "-c", type=str, default="configs/default.yaml", help="Path to config YAML")
    parser.add_argument("--skip", type=int, default=1, help="Process 1 frame every N")
    parser.add_argument("--output", "-o", type=str, default="data/outputs", help="Output directory")
    parser.add_argument("--log", type=str, default="pipeline.log", help="Log file path")
    return parser.parse_args()

def main():
    args = parse_args()
    logger = setup_logging(args.log)

    config = load_config(args.config)
    if args.video:
        config.video.path = args.video
    if args.skip:
        config.video.skip = args.skip
    config.output.dir = args.output

    logger.info(f"Starting pipeline — video: {config.video.path}, skip: {config.video.skip}")

    reader = VideoReader(config)
    frame_count = 0
    for frame_idx, frame in reader.read():
        if frame is None:
            break
        frame_count += 1
        # TODO: segmentation inference (Plan 02)
        result = show_frame("Car Tracking", frame)
        if result == "quit":
            break

    reader.release()
    cv2.destroyAllWindows()
    logger.info(f"Pipeline complete — processed {frame_count} frames")

if __name__ == "__main__":
    main()
```

Also add `cv2.destroyAllWindows()` import at top.
</action>

<acceptance_criteria>
- `python -c "from car_tracking.cli import main; print(main.__doc__)"` runs without ImportError
- `python -c "from car_tracking.cli import parse_args; args = parse_args(['--help'])"` (in try/except SystemExit) works
- `pip install -e .` exits 0 and `car-tracking` command is registered
</acceptance_criteria>

---

## Verification Criteria

- [ ] `pip install -e .` works in a clean environment
- [ ] `car-tracking --help` displays all CLI flags
- [ ] Config loads and merges CLI overrides correctly
- [ ] VideoReader opens a video file and yields frames
- [ ] Logging writes to both file and console
- [ ] Display shows window with pause/quit via keyboard

## Must Haves

- [ ] Project scaffold complete with all __init__.py files
- [ ] Config system loads default.yaml and supports CLI overrides
- [ ] VideoReader reads frames with skip support
- [ ] CLI entry point is installed and functional
