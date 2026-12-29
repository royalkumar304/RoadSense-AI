# RoadSense AI — Test Report

**Date:** 2026-12-29  
**Python Environment:** `..\venv\Scripts\python.exe` (`Python 3.14.6`, `pytest 9.2.0`)  
**Frontend Toolchain:** Node `v26.4.0`, TypeScript `5.7.2`, Vite `6.4.6`

---

## 1. Summary

| Check | Command | Result |
|---|---|---|
| Full Python Test Suite | `..\venv\Scripts\python.exe -m pytest -v` | **41 passed, 2 skipped, 0 failed** (`43` collected) |
| Frontend TypeScript Check | `npx tsc --noEmit` | **Passed** (`exit code 0`) |
| Frontend Production Build | `npm run build` (`tsc -b && vite build`) | **Passed** (`✓ built in 9.68s`, `exit code 0`) |
| Dataset Validator | `..\venv\Scripts\python.exe scripts/validate_dataset.py --dataset dataset\roadsense_yolo` | **Passed** (`6,650` images, `6,073` boxes, `0` leaks) |
| Smoke-Test Checkpoint Eval | `..\venv\Scripts\python.exe ml/evaluate.py --weights runs/smoke_test/weights/best.pt --data config/datasets/random_split.yaml --split test --batch 8 --device cpu --workers 0 --out runs/smoke_test/test_metrics.json` | **Passed** (`mAP50=0.014159`, `exit code 0`, 1-epoch baseline) |

---

## 2. Pytest Breakdown by Suite (`41 passed, 2 skipped, 0 failed`)

| Test File | Passed | Skipped | Failed | Coverage |
|---|---:|---:|---:|---|
| `tests/test_api_integration.py` | `4` | `0` | `0` | Health, model info, invalid upload rejection, `503` model-unavailable check on real India test image, confirmed review priority persistence |
| `tests/test_backend_api.py` | `3` | `0` | `0` | Health & COCO rejection, MIME/size/corrupt upload validation, mocked 4-class detection persistence & path-traversal block |
| `tests/test_video_inference.py` | `4` | `0` | `0` | OpenCV frame sampling (`max_frames=30`), corrupt/invalid video handling, `associate_frames()` track deduplication (no double counting), `503` when weights missing, mocked 4-class video persistence |
| `tests/test_dataset.py` | `2` | `0` | `0` | `dataset/roadsense_yolo` `data.yaml` 4-class schema, splits, manifest, and label spot-checks |
| `tests/test_dataset_availability.py` | `2` | `0` | `0` | Read-only raw/prepared dataset detection without creating files |
| `tests/test_dataset_pipeline.py` | `3` | `0` | `0` | XML→YOLO conversion, SHA-256 deduplication, grouped-split flat-filename guard, CPU training fallback |
| `tests/test_grouped_training.py` | `7` | `0` | `0` | Resume/FileLock, raw converter audit, country holdout, sampling, mixed review export, AP/FP metrics |
| `tests/test_model_selection.py` | `3` | `0` | `0` | Explicit checkpoint selection, no silent COCO fallback, published metrics isolation |
| `tests/test_pothole_adaptation.py` | `4` | `0` | `0` | Box validation, class remapping, deduplication, `isolated_dataset_io` cache/corrupt-JPEG checks |
| `tests/test_review_workflow.py` | `9` | `0` | `0` | Optimistic `409` locking, `422` validation, repair evidence upload, split protection, zip export, frame association |
| `tests/test_inference.py` | `0` | `2` | `0` | Skipped honestly: awaits a checkpoint in `runs/grouped_split/weights/best.pt` or `runs/random_split/weights/best.pt` |

---

## 3. Known Skips & Limitations
- **`tests/test_inference.py` (`2 skipped`):** `find_trained_weights()` checks `runs/grouped_split/weights/best.pt` and `runs/random_split/weights/best.pt`, neither of which exists yet (`runs/smoke_test/weights/best.pt` is a 1-epoch smoke test).
- **Mocked vs. Live Model Inference:** `test_backend_api.py` and `test_video_inference.py` verify end-to-end API, OpenCV decoding, frame sampling, track association, and SQLite persistence using synthetic media and mocked 4-class predictions because no production-quality RoadSense checkpoint exists yet.
