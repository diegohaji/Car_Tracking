---
phase: 1
slug: setup-e-pipeline-base
status: draft
nyquist_compliant: false
wave_0_complete: false
created: 2026-05-23
---

# Phase 1 — Validation Strategy

> Per-phase validation contract for feedback sampling during execution.

---

## Test Infrastructure

| Property | Value |
|----------|-------|
| **Framework** | pytest 7.x |
| **Config file** | none — Wave 0 installs |
| **Quick run command** | `pytest tests/ -x --tb=short` |
| **Full suite command** | `pytest tests/ -v --tb=long` |
| **Estimated runtime** | ~30 seconds |

---

## Sampling Rate

- **After every task commit:** Run `pytest tests/ -x --tb=short`
- **After every plan wave:** Run `pytest tests/ -v --tb=long`
- **Before `/gsd-verify-work`:** Full suite must be green
- **Max feedback latency:** 30 seconds

---

## Per-Task Verification Map

| Task ID | Plan | Wave | Requirement | Test Type | Automated Command | Status |
|---------|------|------|-------------|-----------|-------------------|--------|
| 01-01 | 01 | 1 | REQ-04 | manual | `ls src/` | ⬜ pending |
| 01-02 | 01 | 1 | REQ-01 | manual | `pip list \| grep -E "torch\|opencv\|smp\|bytetrack"` | ⬜ pending |
| 01-03 | 01 | 1 | REQ-02 | unit | `pytest tests/test_pipeline.py -x -v` | ⬜ pending |
| 01-04 | 01 | 1 | REQ-03 | unit | `pytest tests/test_segmentation.py -x -v` | ⬜ pending |
| 01-05 | 01 | 1 | REQ-05 | manual | `python run.py --help` | ⬜ pending |

*Status: ⬜ pending · ✅ green · ❌ red · ⚠️ flaky*

---

## Wave 0 Requirements

- [ ] `tests/test_pipeline.py` — stubs for REQ-02
- [ ] `tests/test_segmentation.py` — stubs for REQ-03
- [ ] `tests/conftest.py` — shared fixtures
- [ ] `pytest` — if not detected

---

## Manual-Only Verifications

| Behavior | Requirement | Why Manual | Test Instructions |
|----------|-------------|------------|-------------------|
| Directory structure | REQ-04 | File-system layout, not code logic | `ls src/pipeline/ src/segmentation/ configs/ models/` |
| Dependency installation | REQ-01 | External packages, not testable in isolation | `pip list \| grep -E "torch\|opencv\|smp"` |
| CLI entry point | REQ-05 | Argument parsing, help output | `python run.py --help` shows all flags |

---

## Validation Sign-Off

- [ ] All tasks have automated verify or Wave 0 dependencies
- [ ] Sampling continuity: no 3 consecutive tasks without automated verify
- [ ] Wave 0 covers all MISSING references
- [ ] No watch-mode flags
- [ ] Feedback latency < 30s
- [ ] `nyquist_compliant: true` set in frontmatter

**Approval:** pending
