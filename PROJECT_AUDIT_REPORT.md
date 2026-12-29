# RoadSense AI — Complete Project Audit Report

**Audit Date:** 2026-12-29  
**Workspace Root:** `C:\Users\Lenovo\Downloads\Capstone_RoadSenseAI-main\Capstone_RoadSenseAI-main`  
**Python Environment:** `C:\Users\Lenovo\Downloads\Capstone_RoadSenseAI-main\venv` (`Python 3.14.6`, `torch==2.15.0+cpu`, `ultralytics==8.4.226`)

---

## 1. Executive Summary

RoadSense AI is a full-stack road-damage inspection and maintenance prioritisation platform built on Python, YOLOv8 (Ultralytics), OpenCV, FastAPI, SQLAlchemy/SQLite, and React + Vite + TypeScript. It enforces the 4-class RDD2022 road-damage taxonomy:

- `D00`: Longitudinal Crack (`0`)
- `D10`: Transverse Crack (`1`)
- `D20`: Alligator Crack (`2`)
- `D40`: Pothole (`3`)

This audit verified the repository across `backend/`, `frontend/`, `ml/`, `models/`, `dataset/`, `data/`, `scripts/`, `tests/`, `runs/`, `config/`, and project root configuration.

---

## 2. Feature & Component Classification

### `IMPLEMENTED AND VERIFIED`
- **FastAPI Backend & REST Endpoints** (`backend/app.py`, `backend/schemas.py`):
  - `GET /api/health`, `GET /api/model/status`, `GET /api/model/info`, `GET /api/experiments`, `GET /api/analytics/summary`, `GET /api/detections`, `GET/POST/PATCH/DELETE /api/inspections`, `POST /api/detect`, and `GET /api/files/{folder}/{filename}`.
  - Strict upload validation (MIME type, extension, byte-size limit, OpenCV `cv2.imdecode` verification), UUID-based stored filenames, path-traversal protection, and environment-configured CORS.
- **SQLite & SQLAlchemy ORM Persistence** (`backend/database.py`, `backend/models.py`):
  - 5 tables initialized in `data/roadsense.db`: `inspections`, `detection_results`, `inspection_reviews`, `review_events`, `confirmed_priorities`.
- **Inspector Review, Repair Evidence & Export Workflow** (`backend/workflow.py`):
  - Revision-controlled review updates (`409` conflict guard), bounding-box bounds validation (`422`), repair evidence image upload, maintenance queue, nearby lookup, and reviewed dataset `.zip` export.
- **YOLO 4-Class Schema Enforcement & Image/Video Inference** (`ml/inference.py`):
  - `RoadDamageDetector` strictly validates `{0: "D00", 1: "D10", 2: "D20", 3: "D40"}`, rejects the 80-class COCO `models/yolov8n.pt` checkpoint, supports CPU and optional CUDA, and generates annotated BGR output images.
  - `predict_video()` samples bounded video frames (`max_frames=30` default, configurable `sample_fps`), releases `cv2.VideoCapture` cleanly, associates adjacent-frame detections via `ml/association.py`, and deduplicates tracked defects before prioritisation.
- **Rule-Based Maintenance Prioritisation** (`ml/prioritisation.py`):
  - `compute_maintenance_priority()` computes transparent decision-support priority scores (`None Detected`, `Low`, `Medium`, `High`, `Urgent review`) from defect class weights, area ratio, road classification multiplier, and optional human override.
- **Frame Association Algorithm** (`ml/association.py`):
  - `box_iou()` and greedy one-to-one adjacent-frame `associate_frames()` verified by unit tests.
- **RDD2022 India Dataset Pipeline & Validation** (`scripts/extract_rdd_country.py`, `scripts/audit_rdd_annotations.py`, `scripts/build_yolo_dataset.py`, `scripts/prepare_splits.py`, `scripts/validate_dataset.py`, `scripts/check_dataset_availability.py`):
  - `6,650` eligible India images (`6,073` bounding boxes) converted and validated in `dataset/roadsense_yolo/` with zero cross-split SHA-256 leakage.
- **Training Pipeline & 1-Epoch Smoke Test** (`ml/train.py`, `config/experiments.json`, `runs/smoke_test/`):
  - Deterministic seeding (`seed=42`, `deterministic=True`), `FileLock` protection, `--resume` support, CPU auto-fallback (`amp=False`), and `best.pt` / `last.pt` checkpoint saving verified.
- **Automated Regression Suite & TypeScript Check:**
  - `pytest`: `41 passed, 2 skipped, 0 failed` (`43` collected, including 4 unit/API tests in `tests/test_video_inference.py` using mocked 4-class predictions and synthetic OpenCV video clips).
  - `npx tsc --noEmit` and `npm run build`: passed with exit code `0`.

### `IMPLEMENTED BUT NOT VERIFIED`
- **Interactive Frontend Browser Flows (`frontend/src/App.tsx`):** TypeScript check and Vite production bundle build cleanly, and Vite served HTTP `200`, but live Chrome DOM interaction tests could not run because Chrome DevTools remote debugging was unavailable.
- **End-to-End 4-Class Image/Video Detection via Live UI:** Image and video inference pipelines are verified via mocked detector tests (`tests/test_backend_api.py`, `tests/test_video_inference.py`), not yet exercised interactively in browser with a multi-epoch trained checkpoint.
- **Extended Evaluation Scripts (`ml/evaluate_grouped.py`, `ml/evaluate_local.py`, `ml/evaluate_preserved.py`):** Helper functions are unit-tested; full CLI execution depends on grouped/local exports.

### `PARTIALLY IMPLEMENTED`
- **RoadSense Model Checkpoints (`runs/smoke_test/weights/best.pt`):**
  - Only a **1-epoch CPU smoke-test checkpoint** exists (`6,502,314` bytes; 1-epoch validation `mAP50 = 0.01657`). It is **not** a production-quality model.
  - `backend/app.py` intentionally does not auto-load `runs/smoke_test` unless `ROADSENSE_WEIGHTS` is explicitly set, keeping `GET /api/model/status` at `model_available: false` and `POST /api/detect` at `HTTP 503` by default.
- **GitHub & Security Hygiene:** `.env.example` and `requirements.txt` are present with zero hardcoded secrets; `.gitignore` was missing at audit time and added in Phase 1.

### `NOT IMPLEMENTED`
- **Live Interactive Browser E2E Suite (Playwright/Cypress):** Frontend builds cleanly and is type-checked, with no browser-driven DOM test harness installed.

### `BLOCKED BY MISSING DATA OR DEPENDENCIES`
- **Full Multi-Epoch Model Training:** `torch==2.15.0+cpu` (`cuda_available=False`); the 1-epoch CPU smoke test took `6,532.55s` (~108.9 minutes), making a full 50-epoch CPU run impractical without CUDA GPU acceleration.
- **Grouped Dataset (`dataset/roadsense_yolo_grouped/`):** India RDD2022 filenames (`India_000000`–`India_009891`) and XMLs lack GPS, route, or sequence metadata, so grouped splitting cannot be performed without multi-country/grouped data. Consequently, `tests/test_inference.py` (`2` tests) remains `SKIPPED`.

---

## 3. Security & Code Quality Observations

- **Secrets Scan:** Zero API keys, tokens, passwords, or `.env` files exist in the repository.
- **Upload & File Serving Guards:** `POST /api/detect` enforces MIME type, extension, byte size (`ROADSENSE_MAX_UPLOAD_MB=15`), and OpenCV decode validity; `/api/files/{folder}/{filename}` restricts reads to `originals`, `annotated`, and `frames` with `Path.resolve().is_relative_to()` path-traversal checks.
- **Ultralytics Settings Warning:** Scripts importing `ultralytics` before `YOLO_CONFIG_DIR` is set emit a non-fatal `PermissionError` trying to read `AppData\Roaming\Ultralytics\settings.json` inside restricted sandboxes.
