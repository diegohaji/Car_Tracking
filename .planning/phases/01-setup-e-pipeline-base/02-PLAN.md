---
id: 02
phase: 1
title: Segmentation Inference — FPN Model + Mask Overlay
wave: 2
depends_on: [01]
autonomous: true
requirements: [REQ-03]
objectives:
  - Load FPN + ResNet-50 model with ImageNet weights
  - Implement preprocessing pipeline (512x512, normalization)
  - Run inference on each frame
  - Overlay segmentation mask on frame
  - Count vehicle pixels for basic vehicle count
---

## Objective

Add real segmentation inference to the pipeline. After this plan, the user sees vehicle segmentation masks overlaid on the video with a basic vehicle count.

## Tasks

### Task 02-01: Model Loader
<read_first>
- src/car_tracking/segmentation/__init__.py
- src/car_tracking/utils/config.py
</read_first>

<action>
Create `src/car_tracking/segmentation/model.py`:

```python
import torch
import torch.nn as nn
import segmentation_models_pytorch as smp
import logging
from pathlib import Path

logger = logging.getLogger("car_tracking")

class SegmentationModel:
    def __init__(self, encoder: str = "resnet50", input_size: int = 512, device: str = "auto"):
        self.input_size = input_size
        self.device = self._resolve_device(device)

        self.model = smp.FPN(
            encoder_name=encoder,
            encoder_weights="imagenet",
            in_channels=3,
            classes=1,  # binary segmentation: car vs background
        )
        self.model.to(self.device)
        self.model.eval()
        logger.info(f"Model loaded: FPN+{encoder} on {self.device}")

        self.preprocess_fn = smp.encoders.get_preprocessing_fn(
            encoder, pretrained="imagenet"
        )

    def _resolve_device(self, device: str) -> torch.device:
        if device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(device)

    @torch.no_grad()
    def predict(self, image):
        original_h, original_w = image.shape[:2]
        import cv2
        resized = cv2.resize(image, (self.input_size, self.input_size),
                             interpolation=cv2.INTER_NEAREST)

        x = self.preprocess_fn(resized)
        x = torch.from_numpy(x).float().permute(2, 0, 1).unsqueeze(0).to(self.device)

        mask = self.model(x)
        mask = torch.sigmoid(mask)
        mask = mask.squeeze().cpu().numpy()

        import cv2 as cv
        mask = cv.resize(mask, (original_w, original_h), interpolation=cv.INTER_NEAREST)
        return mask
```

Note the use of `cv2.INTER_NEAREST` for resize to preserve class boundaries.

Export `SegmentationModel` from `src/car_tracking/segmentation/__init__.py`.
</action>

<acceptance_criteria>
- `python -c "from car_tracking.segmentation.model import SegmentationModel; m = SegmentationModel(); print(m.device)"` runs without error
- Model loads on GPU if `torch.cuda.is_available()` else CPU
- `predict()` returns a numpy array with shape (H, W) and values in [0, 1]
</acceptance_criteria>

---

### Task 02-02: Mask Overlay
<read_first>
- src/car_tracking/segmentation/model.py
- src/car_tracking/pipeline/display.py
</read_first>

<action>
Create `src/car_tracking/segmentation/overlay.py`:

```python
import cv2
import numpy as np

CAR_COLOR = (0, 255, 0)  # BGR green overlay

def apply_mask_overlay(frame: np.ndarray, mask: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    overlay = frame.copy()
    binary = (mask > 0.5).astype(np.uint8) * 255

    colored_mask = np.zeros_like(frame)
    colored_mask[binary > 0] = CAR_COLOR

    result = cv2.addWeighted(overlay, 1.0, colored_mask, alpha, 0)
    return result

def count_vehicles(mask: np.ndarray, min_area: int = 500) -> int:
    binary = (mask > 0.5).astype(np.uint8) * 255
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)

    vehicle_count = 0
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area >= min_area:
            vehicle_count += 1
    return vehicle_count

def draw_counter(frame: np.ndarray, count: int) -> np.ndarray:
    result = frame.copy()
    text = f"Vehicles: {count}"

    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
    bx, by, bw, bh = 10, 10, tw + 20, th + 20

    sub = result[by:by+bh, bx:bx+bw]
    overlay_bg = np.full_like(sub, (0, 0, 0), dtype=np.uint8)
    blended = cv2.addWeighted(sub, 0.6, overlay_bg, 0.4, 0)
    result[by:by+bh, bx:bx+bw] = blended

    cv2.putText(result, text, (bx + 10, by + th + 5),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    return result
```

Export `apply_mask_overlay`, `count_vehicles`, `draw_counter` from `src/car_tracking/segmentation/__init__.py`.
</action>

<acceptance_criteria>
- `python -c "from car_tracking.segmentation.overlay import apply_mask_overlay, count_vehicles, draw_counter; print('ok')"` runs without error
- `apply_mask_overlay` returns a numpy array with same shape as input
- `count_vehicles` returns int >= 0
</acceptance_criteria>

---

### Task 02-03: Integrate Segmentation into Pipeline
<read_first>
- src/car_tracking/cli.py
- src/car_tracking/segmentation/model.py
- src/car_tracking/segmentation/overlay.py
- src/car_tracking/pipeline/display.py
</read_first>

<action>
Update `src/car_tracking/cli.py` to integrate segmentation:

```python
from .segmentation.model import SegmentationModel
from .segmentation.overlay import apply_mask_overlay, count_vehicles, draw_counter

# After load_config and before VideoReader, add:
model = SegmentationModel(
    encoder="resnet50",
    input_size=config.model.input_size,
    device=config.model.device,
)

# Inside the frame loop, before show_frame:
mask = model.predict(frame)
overlaid = apply_mask_overlay(frame, mask)
vehicle_count = count_vehicles(mask)
display_frame = draw_counter(overlaid, vehicle_count)
result = show_frame("Car Tracking", display_frame)
```

Also add `from tqdm import tqdm` and wrap the frame loop with a progress bar:
```python
from tqdm import tqdm
pbar = tqdm(total=reader.total_frames, desc="Processing", unit="frame")
for frame_idx, frame in reader.read():
    ...
    pbar.update(reader.skip)
pbar.close()
```
</action>

<acceptance_criteria>
- `python -c "from car_tracking.cli import main; print('ok')"` runs without ImportError (model loading requires GPU/CPU)
- CLI help text hasn't changed
</acceptance_criteria>

---

## Verification Criteria

- [ ] Model loads with ImageNet weights
- [ ] `predict()` runs within 50ms per frame on GPU (<500ms on CPU)
- [ ] Overlay applies green mask on detected vehicles
- [ ] Connected components counting produces reasonable numbers
- [ ] Styled counter displays on frame with semi-transparent background
- [ ] Model processes frames without memory leak (monitor RAM over 1000 frames)

## Must Haves

- [ ] FPN + ResNet-50 model loads and infers correctly
- [ ] Mask overlay is visible on output frames
- [ ] Vehicle count updates each frame based on segmentation
- [ ] Progress bar shows processing status
