# Walking Skeleton — Rastreamento de Veículos com Segmentação

**Phase:** 1
**Generated:** 2026-05-23

## Capability Proven End-to-End

> A user can run a CLI command pointing to a traffic video file, see each frame processed with vehicle segmentation overlay and live count, and receive a processed video + summary JSON as output.

## Architectural Decisions

| Decision | Choice | Rationale |
|---|---|---|
| Language | Python 3.10+ | Ecosystem dominance in CV/ML (PyTorch, OpenCV, SMP) |
| Package manager | pip + pyproject.toml | Simplicity, no external tooling required; `pip install -e .` for development |
| Video I/O | OpenCV (cv2.VideoCapture / VideoWriter) | Industry standard, hardware acceleration, codec support |
| Segmentation | SMP FPN + ResNet-50 (ImageNet weights) | FPN balances speed/accuracy; ResNet-50 fits RTX 2070 ~15ms/frame; BDD100K fine-tuning deferred to Phase 2 |
| CLI framework | argparse (stdlib) | No external dependency for argument parsing; sufficient for current scope |
| Config format | YAML (PyYAML) | Readable, supports comments, standard in ML projects |
| Logging | logging stdlib + tqdm progress bar | Structured logs for debugging + user-friendly CLI output |
| GPU support | CUDA auto-detect with CPU fallback | `torch.cuda.is_available()` check; zero-config for users with/without GPU |
| Project layout | Layer-based: src/pipeline/, src/segmentation/, src/tracking/, src/analysis/, src/utils/ | Clear separation of responsibilities; each phase adds to its layer |
| Output format | MP4 video + JSON summary | Standard video codec + machine-readable metrics |

## Stack Touched in Phase 1

- [x] Project scaffold (pyproject.toml, src/ layout, lint config, test runner)
- [ ] Routing — CLI entry point with argument parsing (argparse)
- [ ] Database read — OpenCV VideoCapture (video file input)
- [ ] Database write — OpenCV VideoWriter + JSON report (processed output)
- [ ] UI interaction — CLI flags + cv2.imshow() window with pause/resume
- [ ] Deployment — documented `pip install -e .` + `python run.py` local-run command

## Out of Scope (Deferred to Later Slices)

- BDD100K-specific fine-tuning or transfer learning (Phase 2)
- ByteTrack integration or any multi-object tracking (Phase 3)
- Trajectory visualization or analytics dashboard (Phase 4)
- Real-time streaming or camera input
- Web UI or REST API
- Dataset download or management scripts

## Subsequent Slice Plan

Each later phase adds one vertical slice on top of this skeleton without altering its architectural decisions:

- Phase 2: Segmentação Semântica — fine-tune on BDD100K, multi-class vehicle segmentation, bounding box extraction
- Phase 3: Rastreamento com ByteTrack — track vehicles across frames, maintain unique IDs and trajectories
- Phase 4: Análise de Dados e Visualização — traffic metrics, trajectory overlay, dashboard output
