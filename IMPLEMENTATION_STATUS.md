# RoadSense AI — Implementation Status

**Last Updated:** 2026-12-29  
**Assessment Target:** Rudra Dynamics Computer Vision / Software Engineering Assessment

---

## Status Matrix

| Module / Capability | Classification | Evidence & Notes |
|---|---|---|
| FastAPI Core API (`backend/app.py`, `schemas.py`) | **IMPLEMENTED AND VERIFIED** | `/api/health`, `/api/model/status`, `/api/model/info`, `/api/detect`, `/api/detect/video`, `/api/detections`, `/api/inspections` CRUD, `/api/analytics/summary`, `/api/files/{folder}/{filename}` verified via `TestClient` |
| SQLite + SQLAlchemy ORM (`backend/database.py`, `models.py`) | **IMPLEMENTED AND VERIFIED** | 5 normalized tables (`inspections`, `detection_results`, `inspection_reviews`, `review_events`, `confirmed_priorities`) verified in tests and `data/roadsense.db` |
| Review & Maintenance Workflow (`backend/workflow.py`) | **IMPLEMENTED AND VERIFIED** | Optimistic locking (`409`), box/status validation (`422`), repair evidence upload, maintenance queue, `.zip` export (`test_review_workflow.py` 9/9) |
| Upload Security & Path-Traversal Guards | **IMPLEMENTED AND VERIFIED** | MIME + extension + size (`15 MB`) + OpenCV decode checks; UUID storage names; `resolve().is_relative_to()` check; `.gitignore` created |
| YOLO 4-Class Image Inference (`ml/inference.py`) | **IMPLEMENTED AND VERIFIED** | `RoadDamageDetector` enforces `{0: 'D00', 1: 'D10', 2: 'D20', 3: 'D40'}`, rejects COCO `yolov8n.pt`, supports CPU & optional CUDA |
| Rule-Based Maintenance Prioritisation (`ml/prioritisation.py`) | **IMPLEMENTED AND VERIFIED** | Weighted defect + area + road-importance scoring (`None Detected`, `Low`, `Medium`, `High`, `Urgent review`) |
| Frame-to-Frame Track Association (`ml/association.py`) | **IMPLEMENTED AND VERIFIED** | `box_iou()` & greedy one-to-one `associate_frames()` verified by unit tests |
| RDD2022 India Dataset Pipeline (`scripts/*.py`) | **IMPLEMENTED AND VERIFIED** | `6,650` eligible images (`6,073` boxes) converted, split (`4,654`/`998`/`998`), and validated with `0` SHA-256 leaks |
| Training Pipeline (`ml/train.py`, `config/experiments.json`) | **IMPLEMENTED AND VERIFIED** | 1-epoch CPU smoke test completed (`runs/smoke_test/weights/best.pt` & `last.pt`, `seed=42`) |
| 1-Epoch Smoke-Test Evaluation (`ml/evaluate.py`) | **IMPLEMENTED AND VERIFIED** | Evaluated on `998` test images: `mAP50=0.014159`, `mAP50-95=0.003558` (val `mAP50=0.01657`) — smoke-test baseline only |
| React + Vite + TypeScript Dashboard (`frontend/`) | **IMPLEMENTED BUT NOT VERIFIED** | `tsc --noEmit` & `vite build` pass (`0` errors); interactive browser DOM E2E requires Chrome remote debugging |
| Production-Trained 4-Class Model (`runs/random_split`) | **BLOCKED BY MISSING DATA OR DEPENDENCIES** | CPU-only `torch==2.15.0+cpu` took `6,532.55s` (~108.9 min) for 1 epoch; multi-epoch GPU training not yet run |
| Grouped Split Dataset (`dataset/roadsense_yolo_grouped`) | **BLOCKED BY MISSING DATA OR DEPENDENCIES** | India subset lacks scene/route metadata; `test_inference.py` (2 tests) skipped awaiting `runs/random_split` or `runs/grouped_split` |
| Video Upload & MVP Video Inference (`ml/inference.py`, `backend/app.py`, `frontend/`) | **IMPLEMENTED AND VERIFIED** *(mocked detector)* | OpenCV `VideoCapture` bounded frame sampling (`max_frames=30`, max `50 MB`), `associate_frames()` track deduplication, `POST /api/detect/video` (`503` when weights missing), React Video Inspection UI, and 4 automated tests (`tests/test_video_inference.py`). Live real-model video inference remains unverified until a multi-epoch 4-class checkpoint is trained. |

---

## Honest Model Readiness Statement
- `models/yolov8n.pt` is an 80-class COCO pretrained checkpoint and is **rejected** for road-damage inference.
- `runs/smoke_test/weights/best.pt` is a **1-epoch smoke-test checkpoint only** (`val mAP50 = 0.01657`, `test mAP50 = 0.014159`). It is **not** production-ready and is not auto-loaded by default; `GET /api/model/status` reports `model_available: false` unless explicitly configured via `ROADSENSE_WEIGHTS`.
