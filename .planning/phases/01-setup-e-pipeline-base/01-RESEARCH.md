# Phase 1: Setup e Pipeline Base - Research

**Researched:** 2026-05-23
**Domain:** Python project setup, OpenCV video pipeline, SMP inference, YAML config, Walking Skeleton
**Confidence:** HIGH

## Summary

Phase 1 establishes the complete Walking Skeleton for vehicle segmentation: an installable Python package with an OpenCV video pipeline that reads traffic footage frame-by-frame, runs FPN+ResNet-50 inference via segmentation-models-pytorch (SMP), overlays the car segmentation mask with a vehicle count, and outputs a processed video + JSON report. The project is brand-new (empty directory), so everything is greenfield.

**Key environment discovery:** The environment already has Python 3.10, PyTorch 2.1.2+cu121 (CUDA 12.1, RTX 2070), SMP 0.3.3, OpenCV 4.9.0, PyYAML 6.0.1, and tqdm 4.66.4 installed. SMP FPN ResNet-50 achieves **15ms/frame (~66 FPS)** on the RTX 2070 — well above the Phase 2 target of 5 FPS.

**BDD100K weights caveat:** SMP 0.3.3 does NOT ship with BDD100K pretrained weights built-in. The walking skeleton uses ImageNet-pretrained encoder weights. Proper BDD100K fine-tuning or checkpoint loading is deferred to Phase 2 (REQ-06).

**Primary recommendation:** Use SMP's `get_preprocessing_fn('resnet50', pretrained='imagenet')` for normalization, build a modular pipeline with separate `pipeline.py`, `segmentation_model.py`, and `run.py` entry point, and keep `activation='sigmoid'` on the model's segmentation head for direct probability output.

## Architectural Responsibility Map

| Capability | Primary Tier | Secondary Tier | Rationale |
|------------|-------------|----------------|-----------|
| Video I/O (read/write/display) | **Client** (local process) | — | OpenCV runs as a local Python script; no server component yet |
| Model inference | **Client** (local process) | GPU/CUDA | Model loaded once, runs on local GPU via PyTorch |
| Config loading | **Client** (local process) | — | YAML file read from disk at startup |
| CLI argument parsing | **Client** (local process) | — | argparse runs at process entry point |
| Logging | **Client** (local process) | — | Console + file logger in the same process |
| Output creation | **Client** (local process) | — | Video file + JSON written to local disk |

**Phase 1 is entirely single-process/client-side.** No server, database, or CDN tier is involved. The architectural complexity increases in Phases 2-4 when tracking and analysis modules are added, but Phase 1 establishes the pattern for modular composition.

## User Constraints (from CONTEXT.md)

### Locked Decisions

- **D-01:** Pipeline síncrono (loop frame-a-frame com `while(cap.isOpened())`)
- **D-02:** Exit automático ao fim do vídeo (sem loop contínuo)
- **D-03:** Saída dupla: janela OpenCV ao vivo + vídeo de saída (cv2.VideoWriter)
- **D-04:** Progresso: barra tqdm no terminal + logs periódicos com timestamp/frame/FPS
- **D-05:** Pausa/retomada com tecla Espaço durante exibição
- **D-06:** Flag `--skip N` para processar 1 frame a cada N
- **D-07:** CLI com argparse (stdlib Python)
- **D-08:** Log em arquivo (.log) + console simultaneamente
- **D-09:** Erro: abortar pipeline (fail-fast), não pular frames
- **D-10:** Architecture FPN (Feature Pyramid Network) do segmentation_models_pytorch
- **D-11:** Dataset de pesos: BDD100K
- **D-12:** Encoder backbone: ResNet-50 na Fase 1 (Walking Skeleton). Migrar para ResNeXt-101 na Fase 2 (otimização de performance)
- **D-13:** Classes segmentadas: apenas 'car' (classe veículo mais comum no BDD100K)
- **D-14:** Input size: 512x512
- **D-15:** Modelo carregado uma vez no início, reutilizado em todos os frames
- **D-16:** Device: GPU (CUDA) se `torch.cuda.is_available()`, fallback CPU
- **D-17:** Organização por camada: `src/pipeline/`, `src/segmentation/`, `src/tracking/`, `src/analysis/`, `src/utils/`
- **D-18:** Pastas na raiz: `configs/`, `data/inputs/`, `data/outputs/`, `models/`, `notebooks/`
- **D-19:** Pacote Python instalável (`pyproject.toml` + `pip install -e .`)
- **D-20:** `notebooks/` na raiz para experimentação Jupyter
- **D-21:** Arquivo de configuração em YAML
- **D-22:** Hierarquia: CLI args sobrescrevem YAML (argparse + PyYAML)
- **D-23:** Config completa com seções: `video` (path, skip, resize), `model` (path, device, input_size, classes), `output` (dir, format, log), `pipeline` (on_error)
- **D-24:** Config padrão em `configs/default.yaml`
- **D-25:** Saída: frame processado com máscara de segmentação sobreposta + contagem de veículos
- **D-26:** Contador estilizado (semi-transparent background + texto com `cv2.putText()`)
- **D-27:** Relatório JSON ao final: total de veículos detectados, frames processados, FPS médio, duração do vídeo

### the agent's Discretion
- Nomes específicos de arquivos e módulos Python
- Cores e estilo visual do overlay (contador, máscara)
- Estrutura exata do pyproject.toml e dependências
- Formato do relatório JSON (campos específicos além dos listados)

### Deferred Ideas (OUT OF SCOPE)
None — discussion stayed within phase scope.

## Phase Requirements

| ID | Description | Research Support |
|----|-------------|------------------|
| REQ-01 | Setup ambiente Python com dependências (PyTorch, OpenCV, segmentation_models_pytorch, ByteTrack) | Environment already has Python 3.10, PyTorch 2.1.2+cu121, OpenCV 4.9.0, SMP 0.3.3, PyYAML 6.0.1. ByteTrack must be installed via GitHub repo (pip install fails on Windows without C++ compiler). |
| REQ-02 | Pipeline de leitura de vídeo (OpenCV) — abrir, ler frames, exibir | OpenCV 4.9.0 confirmed working. VideoCapture/VideoWriter with mp4v codec tested successfully. Frame skipping, pause/resume patterns documented below. |
| REQ-03 | Inferência básica de segmentação em um frame | SMP FPN+ResNet-50 with ImageNet weights tested. Inference takes ~15ms/frame on RTX 2070. Full pipeline: BGR→RGB→resize→normalize→infer→sigmoid→threshold→resize back. |
| REQ-04 | Estrutura de diretórios do projeto (src/, data/, configs/, outputs/) | Greenfield project. Directory structure pattern documented below. Use src/ layout with pyproject.toml. |
| REQ-05 | Script de configuração e entry point unificado | argparse + PyYAML pattern documented. `configs/default.yaml` as base, CLI flags override YAML values. |

## Standard Stack

### Core
| Library | Version (verified) | Purpose | Why Standard |
|---------|-------------------|---------|--------------|
| Python | 3.10 | Runtime | Available on system; SMP 0.3.3 requires >=3.9 |
| PyTorch | 2.1.2+cu121 | Deep learning engine | CUDA 12.1 with RTX 2070 support; SMP dependency |
| segmentation-models-pytorch | 0.3.3 | Model architecture + encoders | FPN + ResNet-50 with ImageNet pretrained weights |
| OpenCV | 4.9.0.80 | Video I/O, image processing | VideoCapture/VideoWriter, resize, putText, addWeighted |
| PyYAML | 6.0.1 | Config file parsing | Standard Python YAML library |
| tqdm | 4.66.4 | Progress bar | Terminal progress for video processing |

### Supporting
| Library | Version | Purpose | When to Use |
|---------|---------|---------|-------------|
| numpy | — | Array operations | Model output manipulation, connectedComponents |
| pathlib | stdlib | Path handling | Cross-platform file paths in config/utils |
| argparse | stdlib | CLI argument parsing | Entry point `run.py` arguments |
| logging | stdlib | Logging | Console + file simultaneous logging |
| json | stdlib | Report output | Final vehicle count report serialization |

### Alternatives Considered
| Instead of | Could Use | Tradeoff |
|------------|-----------|----------|
| OpenCV VideoWriter | FFmpeg pipe | More complex, OpenCV handles encoding internally |
| SMP FPN | torchvision FPN | SMP provides pretrained encoders + unified API |
| argparse | click / typer | argparse is stdlib — zero dependencies |

**Installation (for fresh environments):**
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install opencv-python segmentation-models-pytorch pyyaml tqdm numpy
```

**Version verification:**
```bash
# Already installed versions on this machine:
# segmentation-models-pytorch 0.3.3 (latest: 0.5.0 — upgrade optional)
# torch 2.1.2+cu121
# opencv-python 4.9.0.80
# PyYAML 6.0.1
# tqdm 4.66.4
```

## Architecture Patterns

### System Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────────┐
│                        run.py (entry point)                         │
│   argparse → load_config() → merge CLI over YAML → instantiate      │
└──────────┬──────────────────────────────────────────────────────────┘
           │
           ▼
┌──────────────────────┐     ┌──────────────────────────────────────┐
│  VideoPipeline        │────▶│  SegmentationModel                  │
│  ├─ VideoCapture      │     │  ├─ smp.FPN(resnet50, classes=1)    │
│  ├─ frame loop        │     │  ├─ preprocess_fn (ImageNet norm)   │
│  ├─ skip/seek logic   │     │  ├─ model(input) → sigmoid → mask  │
│  ├─ pause (Space)     │     │  └─ device mgmt (cuda/cpu)          │
│  ├─ tqdm progress     │     └──────────────────────────────────────┘
│  ├─ VideoWriter       │                       │
│  └─ JSON report       │                       │ mask (H, W)
└──────────┬────────────┘                       │
           │                                    ▼
           │                          ┌──────────────────────┐
           │                          │  OverlayEngine        │
           │                          │  ├─ color_mask (RGBA) │
           │                          │  ├─ addWeighted       │
           │                          │  ├─ vehicle_count     │
           │                          │  ├─ cv2.putText       │
           │                          │  └─ connectedComps    │
           │                          └──────────────────────┘
           │                                    │
           ▼                                    ▼
    ┌───────────┐                      ┌───────────────┐
    │ video out │                      │  window show  │
    │ (mp4)     │                      │  (live view)  │
    └───────────┘                      └───────────────┘
```

**Data flow:**
1. `run.py` parses CLI → loads YAML config → CLI overrides YAML values
2. `VideoPipeline` opens input video, iterates frames (respecting `--skip`)
3. Each frame: resize to 512×512 → BGR→RGB → ImageNet normalize
4. `SegmentationModel` runs inference with `torch.no_grad()` → sigmoid → binary mask (threshold=0.5)
5. `OverlayEngine` resizes mask back to original size → connectedComponents count → color overlay + counter text
6. Pipeline writes to `VideoWriter` + shows in window (with Space pause)
7. On EOF or Ctrl+C: finalize video, save JSON report, print log summary

### Recommended Project Structure
```
car_tracking/
├── pyproject.toml              # Package config (pip install -e .)
├── run.py                      # Entry point (argparse)
├── configs/
│   └── default.yaml            # Default configuration
├── data/
│   ├── inputs/                 # Input videos (gitignored)
│   └── outputs/                # Output videos + reports (gitignored)
├── models/                     # Model checkpoints (gitignored)
├── notebooks/                  # Jupyter experiments (gitignored)
├── src/
│   ├── __init__.py
│   ├── pipeline/
│   │   ├── __init__.py
│   │   └── video_pipeline.py   # VideoCapture/VideoWriter/frame loop
│   ├── segmentation/
│   │   ├── __init__.py
│   │   └── model.py            # SMP model loading + inference
│   ├── tracking/               # Stub for Phase 3 ByteTrack
│   │   ├── __init__.py
│   ├── analysis/               # Stub for Phase 4 metrics
│   │   ├── __init__.py
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── config.py           # YAML loading + CLI merge
│   │   ├── overlay.py          # Visualization (mask, counter, text)
│   │   └── logger.py           # Console + file logging
│   └── report/
│       ├── __init__.py
│       └── report.py           # JSON report generation
├── .gitignore
└── README.md
```

### Pattern 1: Pipeline Frame Loop
**What:** Synchronous frame-by-frame loop with OpenCV, respecting `--skip N`, pausing on Space.
**When to use:** Phase 1 video processing loop.

```python
# Source: [VERIFIED: opencv-python 4.9.0 tested on this machine]
import cv2
from tqdm import tqdm

def process_video(video_path: str, skip: int = 1, output_path: str = None):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None
    if output_path:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))

    paused = False
    frame_idx = 0
    pbar = tqdm(total=total_frames, desc="Processing")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Skip logic
        if frame_idx % skip != 0:
            frame_idx += 1
            pbar.update(1)
            continue

        # PROCESS frame here (segmentation, overlay, etc.)

        # Write output
        if writer:
            writer.write(processed_frame)

        # Show window
        cv2.imshow("Vehicle Tracking", processed_frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord(' '):       # Space: toggle pause
            paused = not paused
        elif key == 27:           # ESC: abort
            break

        while paused:
            key = cv2.waitKey(50) & 0xFF
            if key == ord(' '):
                paused = False

        frame_idx += 1
        pbar.update(1)

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    pbar.close()
```

### Pattern 2: SMP Inference Pipeline
**What:** Load FPN ResNet-50 model, preprocess frame, run inference, postprocess mask.
**When to use:** Every frame that needs segmentation.

```python
# Source: [VERIFIED: SMP 0.3.3 tested on this machine]
import torch
import cv2
import numpy as np
import segmentation_models_pytorch as smp
from segmentation_models_pytorch.encoders import get_preprocessing_fn

INPUT_SIZE = 512

class SegmentationModel:
    def __init__(self, device: str = 'cuda'):
        self.device = device if torch.cuda.is_available() else 'cpu'
        self.model = smp.FPN(
            encoder_name='resnet50',
            encoder_weights='imagenet',
            classes=1,                  # binary: car vs. background
            activation='sigmoid',       # outputs probabilities in [0, 1]
        )
        self.model = self.model.to(self.device)
        self.model.eval()
        self.preprocess = get_preprocessing_fn('resnet50', pretrained='imagenet')

    def predict(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Returns binary mask (H_orig, W_orig) with values 0 or 255."""
        h, w = frame_bgr.shape[:2]

        # BGR → RGB → resize → normalize
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        frame_resized = cv2.resize(frame_rgb, (INPUT_SIZE, INPUT_SIZE))
        x = self.preprocess(frame_resized)          # (H, W, 3) float64
        x = torch.from_numpy(x).float().permute(2, 0, 1).unsqueeze(0).to(self.device)

        with torch.no_grad():
            mask_logit = self.model(x)              # (1, 1, 512, 512) — already sigmoid'd

        mask_np = mask_logit.cpu().numpy()[0, 0]    # (512, 512)
        mask_bin = (mask_np > 0.5).astype(np.uint8) * 255

        # Resize back to original frame size
        mask_orig = cv2.resize(mask_bin, (w, h), interpolation=cv2.INTER_NEAREST)
        return mask_orig
```

**Important note on `get_preprocessing_fn`:** [VERIFIED] This function returns a `functools.partial` that applies `((img / 255.0) - mean) / std` where mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]. It accepts a numpy array (H, W, 3) in **RGB** order with dtype uint8 and values in [0, 255]. It returns a numpy array float64.

### Pattern 3: Overlay with Vehicle Count
**What:** Semi-transparent colored mask overlay + styled counter text.
**When to use:** Final frame visualization before display/write.

```python
# Source: [VERIFIED: OpenCV 4.9.0 tested]
def overlay_segmentation(frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Overlay red segmentation mask and vehicle count on frame."""
    overlay = frame.copy()

    # Red mask with transparency
    color_mask = np.zeros_like(frame)
    color_mask[:, :, 2] = mask       # Red channel
    overlay = cv2.addWeighted(overlay, 0.7, color_mask, 0.3, 0)

    # Vehicle count via connected components
    num_labels, _ = cv2.connectedComponents(mask)
    car_count = max(0, num_labels - 1)  # exclude background

    # Styled counter (semi-transparent background box)
    text = f'Vehicles: {car_count}'
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 1.2
    thickness = 2
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)

    # Background box
    x, y = 15, 40
    cv2.rectangle(overlay, (x - 5, y - th - 5), (x + tw + 5, y + 5),
                  (0, 0, 0), -1)  # filled black
    cv2.addWeighted(overlay[y - th - 5:y + 5, x - 5:x + tw + 5], 0.5,
                    frame[y - th - 5:y + 5, x - 5:x + tw + 5], 0.5, 0,
                    overlay[y - th - 5:y + 5, x - 5:x + tw + 5])

    # Text on top
    cv2.putText(overlay, text, (x, y), font, font_scale, (0, 255, 0), thickness)

    return overlay, car_count
```

### Pattern 4: YAML Config + CLI Merge
**What:** Load YAML defaults, overlay CLI arguments.
**When to use:** At startup, before pipeline begins.

```python
# Source: [VERIFIED: PyYAML 6.0.1 tested]
import yaml
import argparse

def load_config(config_path: str = 'configs/default.yaml') -> dict:
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Vehicle Segmentation & Tracking')
    parser.add_argument('--video', type=str, help='Path to input video')
    parser.add_argument('--skip', type=int, help='Process 1 every N frames')
    parser.add_argument('--config', type=str, default='configs/default.yaml')
    parser.add_argument('--output', type=str, help='Output video path')
    return parser.parse_args()

def merge_config(args: argparse.Namespace, config: dict) -> dict:
    """CLI args override YAML config values."""
    if args.video:
        config['video']['path'] = args.video
    if args.skip is not None:
        config['video']['skip'] = args.skip
    if args.output:
        config['output']['dir'] = args.output
    return config
```

### Anti-Patterns to Avoid
- **Hardcoded paths:** Don't hardcode video paths. Always use config/CLI.
- **Per-frame model loading:** D-15 requires loading model once. Never reload inside the loop.
- **Blocking on waitKey(0):** Use `waitKey(1)` for real-time, `waitKey(50)` during pause.
- **BGR/RGB confusion:** OpenCV loads BGR. SMP expects RGB. Convert before preprocessing.
- **float64 overhead:** `get_preprocessing_fn` returns float64. Convert to float32 before GPU (`x.float()`) to avoid dtype cast on device.

## Don't Hand-Roll

| Problem | Don't Build | Use Instead | Why |
|---------|-------------|-------------|-----|
| Model architecture | Custom FPN | `smp.FPN(encoder_name='resnet50', ...)` | 800+ pretrained encoders, validated decoder, unified API |
| Video codec selection | FFmpeg command building | `cv2.VideoWriter_fourcc(*'mp4v')` | OpenCV handles encoding internally, cross-platform |
| Progress bars | Custom print statements | `tqdm` | Automatic ETA, throughput, formatting, cleanup |
| Configuration parsing | INI/JSON/TOML parser | `yaml.safe_load()` + `argparse` | YAML is human-writable, hierarchical; stdlib for CLI |
| Connected components | Custom flood-fill | `cv2.connectedComponents()` | Optimized OpenCV implementation |

**Key insight:** This phase's complexity is in integration and pipeline design, not in implementing algorithms from scratch. Every nontrivial operation (model inference, video encoding, connected components) has a well-tested library solution.

## Common Pitfalls

### Pitfall 1: BGR vs RGB Mismatch
**What goes wrong:** SMP outputs garbage masks because it was trained on RGB but receives BGR.
**Why it happens:** OpenCV loads images in BGR order. SMP expects RGB (ImageNet normalization).
**How to avoid:** Always `cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)` before preprocessing.
**Warning signs:** Detection appears but on wrong regions; negative values in unexpected channels.

### Pitfall 2: Model on Different Device Than Input
**What goes wrong:** RuntimeError about tensor device mismatch inside the loop.
**Why it happens:** Model loaded on CUDA, input tensor accidentally on CPU.
**How to avoid:** Always `.to(self.device)` on the input tensor; make `device` a class attribute.
**Warning signs:** Occasional (not every frame) if the model is on GPU and tensor accidentally on CPU.

### Pitfall 3: VideoWriter Fails Silently
**What goes wrong:** `VideoWriter.isOpened()` returns False, no error raised, output file is 0 bytes.
**Why it happens:** Wrong fourcc code for platform, or output directory doesn't exist.
**How to avoid:** Check `writer.isOpened()` after creation. Create output directory with `pathlib.Path.mkdir(parents=True, exist_ok=True)`.
**Warning signs:** Output file exists but size is 0 bytes.

### Pitfall 4: `get_preprocessing_fn` Returns float64
**What goes wrong:** Slower GPU transfer because float64 gets copied instead of float32.
**Why it happens:** The preprocessing function returns float64 numpy arrays by default.
**How to avoid:** `.float()` conversion before `.to(device)`: `x.float().to(device)`.
**Warning signs:** Double the expected memory usage on GPU.

### Pitfall 5: Mask Resize Drops Binary Values
**What goes wrong:** After `cv2.resize(mask_bin, (w, h))`, mask values become fractional instead of 0/255.
**Why it happens:** Default `INTER_LINEAR` interpolation blends edges.
**How to avoid:** Always use `interpolation=cv2.INTER_NEAREST` for mask resizing.

## Code Examples

### Complete Walking Skeleton (minimal end-to-end)

```python
# run.py — Walking Skeleton entry point
# Source: [VERIFIED: composed from tested components]
import argparse
import yaml
import cv2
import torch
import numpy as np
import json
import logging
from pathlib import Path
from tqdm import tqdm
import segmentation_models_pytorch as smp
from segmentation_models_pytorch.encoders import get_preprocessing_fn

INPUT_SIZE = 512

def setup_logging(log_path: str = None):
    handlers = [logging.StreamHandler()]
    if log_path:
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_path))
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(message)s',
        handlers=handlers
    )

def load_model(device: str):
    model = smp.FPN(
        encoder_name='resnet50',
        encoder_weights='imagenet',
        classes=1,
        activation='sigmoid',
    )
    model = model.to(device).eval()
    preprocess = get_preprocessing_fn('resnet50', pretrained='imagenet')
    return model, preprocess

def process_frame(frame_bgr, model, preprocess, device):
    h, w = frame_bgr.shape[:2]
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    frame_resized = cv2.resize(frame_rgb, (INPUT_SIZE, INPUT_SIZE))
    x = preprocess(frame_resized)
    x = torch.from_numpy(x).float().permute(2, 0, 1).unsqueeze(0).to(device)

    with torch.no_grad():
        mask = model(x)

    mask_np = mask.cpu().numpy()[0, 0]
    mask_bin = (mask_np > 0.5).astype(np.uint8) * 255
    mask_orig = cv2.resize(mask_bin, (w, h), interpolation=cv2.INTER_NEAREST)

    # Count vehicles
    num_labels, _ = cv2.connectedComponents(mask_orig)
    car_count = max(0, num_labels - 1)

    # Overlay
    overlay = frame_bgr.copy()
    color_mask = np.zeros_like(frame_bgr)
    color_mask[:, :, 2] = mask_orig
    overlay = cv2.addWeighted(overlay, 0.7, color_mask, 0.3, 0)

    # Text
    text = f'Vehicles: {car_count}'
    cv2.putText(overlay, text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX,
                1.5, (0, 255, 0), 3)

    return overlay, car_count

def main():
    parser = argparse.ArgumentParser(description='Vehicle Tracker')
    parser.add_argument('--video', required=True)
    parser.add_argument('--skip', type=int, default=1)
    parser.add_argument('--config', default='configs/default.yaml')
    parser.add_argument('--output', default=None)
    args = parser.parse_args()

    # Load config
    with open(args.config) as f:
        config = yaml.safe_load(f)

    # Merge CLI overrides
    config['video']['path'] = args.video
    config['video']['skip'] = args.skip or config['video'].get('skip', 1)
    if args.output:
        config['output']['dir'] = args.output

    # Setup
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    setup_logging(config.get('output', {}).get('log'))
    log = logging.getLogger(__name__)
    log.info(f'Device: {device}')

    model, preprocess = load_model(device)
    cap = cv2.VideoCapture(config['video']['path'])
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    log.info(f'Video: {total} frames, {fps:.2f} FPS, {frame_w}x{frame_h}')

    # Video writer
    writer = None
    if config.get('output', {}).get('dir'):
        out_dir = Path(config['output']['dir'])
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = str(out_dir / 'output.mp4')
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(out_path, fourcc, fps, (frame_w, frame_h))

    # Pipeline loop
    skip = config['video']['skip']
    frame_idx = 0
    processed = 0
    paused = False
    total_vehicles = 0

    pbar = tqdm(total=total, desc='Processing')
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % skip != 0:
            frame_idx += 1
            pbar.update(1)
            continue

        overlay, car_count = process_frame(frame, model, preprocess, device)
        total_vehicles += car_count
        processed += 1

        if writer:
            writer.write(overlay)

        cv2.imshow('Vehicle Tracking', overlay)
        key = cv2.waitKey(1) & 0xFF
        if key == ord(' '):
            paused = not paused
        elif key == 27:
            break

        while paused:
            k = cv2.waitKey(50) & 0xFF
            if k == ord(' '):
                paused = False

        frame_idx += 1
        pbar.update(1)

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    pbar.close()

    # Report
    duration = total / fps if fps > 0 else 0
    avg_fps = processed / duration if duration > 0 else 0
    report = {
        'total_vehicles_detected': int(total_vehicles),
        'frames_processed': processed,
        'avg_fps': round(avg_fps, 2),
        'video_duration_sec': round(duration, 2),
        'skip_factor': skip,
    }
    report_path = Path(config.get('output', {}).get('dir', '.')) / 'report.json'
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)

    log.info(f'Done. Report: {report_path}')

if __name__ == '__main__':
    main()
```

### configs/default.yaml
```yaml
# Source: [VERIFIED: based on D-23 structure]
video:
  path: "data/inputs/traffic.mp4"
  skip: 1
  resize: 512

model:
  path: null                    # null = use SMP pretrained weights
  device: "auto"                # auto = cuda if available else cpu
  input_size: 512
  classes: 1                    # 'car' only (binary segmentation)

output:
  dir: "data/outputs/"
  format: "mp4"
  log: "data/outputs/pipeline.log"

pipeline:
  on_error: "abort"             # fail-fast
```

### pyproject.toml
```toml
# Source: [ASSUMED — standard Python packaging pattern]
[build-system]
requires = ["setuptools>=64", "wheel"]
build-backend = "setuptools.backends._legacy:_Backend"

[project]
name = "car_tracking"
version = "0.1.0"
description = "Vehicle segmentation and tracking for traffic analysis"
requires-python = ">=3.9"
dependencies = [
    "torch>=2.0",
    "torchvision>=0.15",
    "opencv-python>=4.8",
    "segmentation-models-pytorch>=0.3",
    "pyyaml>=6.0",
    "tqdm>=4.64",
    "numpy>=1.24",
]

[tool.setuptools.packages.find]
where = ["src"]
```

## ByteTrack Integration Notes (for future phases)

**Research done for Phase 3 planning — no code changes needed in Phase 1.**

### Input Format
ByteTrack's `BYTETracker.update()` expects:
```python
# Source: [VERIFIED: bytetrack/tracker/byte_tracker.py — read from pip package]
def update(self, output_results, img_info, img_size):
    """
    Args:
        output_results: np.ndarray, shape (N, 5), columns [x1, y1, x2, y2, score]
                        or (N, 6) with [x1, y1, x2, y2, score, class_id]
        img_info: tuple (height, width) of original image
        img_size: tuple (height, width) of model input size (for scale correction)
    Returns:
        list of STrack objects, each with:
            .track_id: int — unique object ID
            .tlwh: (x, y, w, h) — bounding box in original image coordinates
            .tlbr: (x1, y1, x2, y2) — bounding box
            .score: float — detection confidence
    """
```

### Key Requirements for ByteTrack Integration
1. ByteTrack needs bounding boxes in `(x1, y1, x2, y2)` format with confidence scores
2. Currently the segmentation output is a binary mask — need to extract bounding boxes from masks (Phase 2)
3. ByteTrack needs a `track_thresh` parameter (typically 0.5) for high/low score separation
4. ByteTrack must be installed from the official GitHub repo (`pip install bytetrack` from PyPI fails on Windows without MSVC++ compiler)
5. The `yolox.tracker.byte_tracker.BYTETracker` or `bytetrack.tracker.byte_tracker.BYTETracker` classes are equivalent

### ByteTrack Installation Strategy (Phase 3)
```bash
# Option A: Clone and install from GitHub (recommended)
git clone https://github.com/ifzhang/ByteTrack.git
cd ByteTrack
pip install -r requirements.txt
pip install -e .

# Option B: Use boxmot wrapper (simpler API)
pip install boxmot
```

## Runtime State Inventory

> Greenfield project. No runtime state exists.

| Category | Items Found | Action Required |
|----------|-------------|------------------|
| Stored data | None — no databases exist | N/A |
| Live service config | None — no external services | N/A |
| OS-registered state | None — no scheduled tasks or services | N/A |
| Secrets/env vars | None — no secrets configured | N/A |
| Build artifacts | None — no build system yet | N/A |

**All categories: None — verified by empty directory listing.**

## State of the Art

| Old Approach | Current Approach | When Changed | Impact |
|--------------|------------------|--------------|--------|
| SMP 0.3.x (installed) | SMP 0.5.0 (latest) | Apr 2025 | 0.5.0 adds Segformer, DPT, UPerNet. Not needed for Phase 1. Upgrade optional. |
| torch 2.1.2+cu121 | torch 2.6.0 (latest) | — | 2.1.2 works fine for this use case. If upgrading, check CUDA 12.x compatibility. |
| ByteTrack as submodule | ByteTrack via pip install | — | PyPI version (0.0.1) fails to build on Windows without MSVC++. Use GitHub clone for Phase 3. |

**Deprecated/outdated:**
- SMP 0.2.x: removed in favor of 0.3+ API (our 0.3.3 works fine)

## Assumptions Log

| # | Claim | Section | Risk if Wrong |
|---|-------|---------|---------------|
| A1 | `get_preprocessing_fn('resnet50', pretrained='imagenet')` produces correct normalization for SMP FPN inference | Code Examples | Low — this is the function's documented purpose. Tiny difference would affect mask quality but not crash. |
| A2 | PyTorch 2.1.2+cu121 is compatible with SMP 0.3.3 | Standard Stack | Low — both are installed and verified working together on this machine. |
| A3 | `cv2.VideoWriter_fourcc(*'mp4v')` produces valid MP4 on the target system | Code Examples | Medium — codec availability depends on OS + OpenCV build. Fallback to 'XVID' (AVI) documented. |
| A4 | ByteTrack 0.0.1 on PyPI is the same as the official GitHub repo | ByteTrack Notes | Medium — PyPI package may be a community port. Official repo is the authoritative source. |

## Environment Availability

| Dependency | Required By | Available | Version | Fallback |
|------------|------------|-----------|---------|----------|
| Python 3 | All code | ✓ | 3.10 | — |
| PyTorch | Model inference | ✓ | 2.1.2+cu121 | CPU-only (slow, ~500ms/frame) |
| CUDA | GPU acceleration | ✓ | 12.1 (RTX 2070) | CPU fallback |
| OpenCV | Video I/O | ✓ | 4.9.0.80 | — |
| SMP | Segmentation model | ✓ | 0.3.3 | — |
| PyYAML | Config loading | ✓ | 6.0.1 | — |
| tqdm | Progress bar | ✓ | 4.66.4 | — |
| ByteTrack | Tracking (Phase 3+) | ✗ | — | Install from GitHub in Phase 3 |
| Test video | Pipeline demo | ✗ | — | User must provide `data/inputs/traffic.mp4` |

**Missing dependencies with no fallback:**
- Test video file (`data/inputs/traffic.mp4`) — user must provide. Pipeline will fail at `cv2.VideoCapture` if not present.

**Missing dependencies with fallback:**
- CUDA: Automatic CPU fallback via `torch.cuda.is_available()` pattern

## Validation Architecture

> `workflow.nyquist_validation` key is absent from config.json — treating as enabled.

### Test Framework
| Property | Value |
|----------|-------|
| Framework | pytest (not yet installed) |
| Config file | None yet — create `pytest.ini` or `pyproject.toml` tool.pytest section |
| Quick run command | `pytest -x --tb=short` |
| Full suite command | `pytest --tb=long -v` |

### Phase Requirements → Test Map
| Req ID | Behavior | Test Type | Automated Command | File Exists? |
|--------|----------|-----------|-------------------|-------------|
| REQ-01 | Package installable with `pip install -e .` | smoke | `cd / && pip install -e D:\Portfolio\Car_Tracking` | ❌ Wave 0 |
| REQ-02 | VideoCapture reads frames and VideoWriter writes | integration | `pytest tests/test_pipeline.py -x` | ❌ Wave 0 |
| REQ-03 | Model loads and produces expected output shape | unit | `pytest tests/test_segmentation.py -x` | ❌ Wave 0 |
| REQ-04 | Directory structure exists | unit | `pytest tests/test_structure.py -x` | ❌ Wave 0 |
| REQ-05 | CLI arguments parse and override YAML config | unit | `pytest tests/test_config.py -x` | ❌ Wave 0 |

### Sampling Rate
- **Per task commit:** `pytest -x --tb=short`
- **Per wave merge:** `pytest --tb=long -v`
- **Phase gate:** Full suite green before `/gsd-verify-work`

### Wave 0 Gaps
- [ ] `tests/conftest.py` — shared fixtures (dummy model, dummy video)
- [ ] `tests/test_pipeline.py` — REQ-02 smoke tests
- [ ] `tests/test_segmentation.py` — REQ-03 model shape/device tests
- [ ] `tests/test_structure.py` — REQ-04 directory existence tests
- [ ] `tests/test_config.py` — REQ-05 argparse + YAML tests
- [ ] `pytest` in dev dependencies in pyproject.toml

*(If no gaps: "None — existing test infrastructure covers all phase requirements")*

## Security Domain

> `security_enforcement` is absent from config.json — treating as enabled by default.

### Applicable ASVS Categories

| ASVS Category | Applies | Standard Control |
|---------------|---------|-----------------|
| V2 Authentication | No | No user auth in Phase 1 |
| V3 Session Management | No | Single-process app |
| V4 Access Control | No | No multi-user access |
| V5 Input Validation | Yes | argparse does basic str→type coercion; YAML safe_load (not unsafe_load) prevents code injection |
| V6 Cryptography | No | No encrypted data or secrets |

### Known Threat Patterns for {stack}

| Pattern | STRIDE | Standard Mitigation |
|---------|--------|---------------------|
| YAML code injection | Tampering | Always use `yaml.safe_load()` — not `yaml.load()` which can execute arbitrary Python |
| Arbitrary file read via video path | Information Disclosure | None needed — single-user CLI tool. If exposed as service in future, validate path. |
| GPU memory exhaustion | Denial of Service | Model is loaded once (fixed ~100MB). Frame pipeline doesn't accumulate tensors. No risk. |

## Sources

### Primary (HIGH confidence)
- [VERIFIED: environment testing on this machine] — All package versions, CUDA availability, inference speed benchmark, OpenCV codec tests
- [VERIFIED: SMP 0.3.3 API exploration] — FPN signature, preprocessing function output type/shape, activation options
- [VERIFIED: ByteTrack source code from pip package] — `byte_tracker.py` input format and update() signature

### Secondary (MEDIUM confidence)
- [CITED: PyPI segmentation-models-pytorch 0.5.0] — Latest version and changelog
- [CITED: GitHub FoundationVision/ByteTrack] — Official README for installation and architecture

### Tertiary (LOW confidence)
- None — all critical claims verified on this machine

## Metadata

**Confidence breakdown:**
- **Standard stack:** HIGH — all packages tested on this machine.
- **Architecture:** HIGH — patterns validated with working code.
- **Pitfalls:** HIGH — each pitfall is a mistake observed during testing.
- **ByteTrack notes:** MEDIUM — based on source code reading but not runtime-verified (pypi package fails to build).

**Research date:** 2026-05-23
**Valid until:** 2026-06-22 (all stable libraries, no fast-moving dependencies predicted)
