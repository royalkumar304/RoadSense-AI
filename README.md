# RoadSense AI

**AI-Powered Road Damage Detection, Inspection & Maintenance Prioritisation**

RoadSense AI is a full-stack Computer Vision and backend engineering application built with **Python**, **YOLOv8 (Ultralytics)**, **OpenCV**, **FastAPI**, **SQLAlchemy / SQLite**, and **React + Vite + TypeScript**. It detects four road-damage categories from the RDD2022 taxonomy, persists inspection records, and computes transparent rule-based maintenance priority scores.

| Class ID | Code | Damage Category | Maintenance Weight |
|---:|---|---|---:|
| `0` | `D00` | Longitudinal Crack | `1.0` |
| `1` | `D10` | Transverse Crack | `1.2` |
| `2` | `D20` | Alligator Crack | `2.0` |
| `3` | `D40` | Pothole | `3.0` |

---

## Features

- **Strict 4-Class YOLO Inference (`ml/inference.py`):** Validates checkpoint class maps (`{0: 'D00', 1: 'D10', 2: 'D20', 3: 'D40'}`), refuses generic 80-class COCO baselines for road inference, supports CPU and optional CUDA, and draws BGR bounding-box annotations.
- **Rule-Based Maintenance Prioritisation (`ml/prioritisation.py`):** Computes decision-support priority (`None Detected`, `Low`, `Medium`, `High`, `Urgent review`) from defect weights, normalized box area, road classification multiplier, and optional inspector overrides.
- **FastAPI REST Backend & SQLite Persistence (`backend/`):** Image upload validation (MIME, extension, size, OpenCV decoding), UUID-safe media storage, path-traversal protection, inspection CRUD, analytics summary, and human-in-the-loop review/repair/export workflows.
- **React + Vite + TypeScript Dashboard (`frontend/`):** Dashboard KPIs & charts, drag-and-drop image & video inspection, detection results (including video candidate tracks), searchable/filterable history, and live model status diagnostics.
- **MVP Video Inference & Adjacent-Frame Tracking (`ml/inference.py`, `ml/association.py`, `POST /api/detect/video`):** Bounded OpenCV frame sampling (`max_frames=30`, `50 MB` max upload), IoU-based candidate track association (`associate_frames()`), and deduplicated defect prioritisation (verified with mocked 4-class predictions and synthetic video clips; real-model video accuracy awaits multi-epoch training).

---

## Architecture

```text
React + Vite + TypeScript (frontend/)
        │  REST JSON / Multipart Upload (/api/*)
        ▼
FastAPI Backend (backend/app.py, workflow.py)
   ├── SQLAlchemy ORM ──► SQLite (data/roadsense.db)
   ├── Local Media Store (data/originals, data/annotated, data/frames)
   └── ML Pipeline (ml/)
         ├── RoadDamageDetector (ml/inference.py, Ultralytics YOLOv8)
         ├── compute_maintenance_priority (ml/prioritisation.py)
         └── associate_frames (ml/association.py)
```

---

## Technology Stack

- **Computer Vision / ML:** Python 3.14.6, PyTorch (`2.15.0+cpu`), Ultralytics (`8.4.226`), OpenCV (`5.1.0`), NumPy, Pillow
- **Backend & Database:** FastAPI (`0.165.1`), Uvicorn (`0.55.0`), Pydantic (`2.14.4`), SQLAlchemy (`2.1.9`), SQLite
- **Frontend:** React 19, TypeScript 5.7, Vite 6.4, Lucide Icons
- **Reproducible RDD2022 Dataset Pipeline (`scripts/`):** Safe nested-zip extraction, XML integrity auditing, 4-class YOLO conversion, SHA-256 deduplication, and leakage validation (`6,650` India images, `6,073` boxes, `0` cross-split leaks).
- **Testing:** `pytest 9.2.0` (`41 passed, 2 skipped, 0 failed`), `tsc --noEmit`, `vite build`

---

## Project Folder Structure

```text
Capstone_RoadSenseAI-main/
├── backend/                        # FastAPI app, SQLite ORM, Pydantic schemas, review workflow
├── config/                         # Experiment configs & dataset YAML definitions
├── data/                           # Runtime SQLite DB & uploaded/annotated images (gitignored)
├── dataset/                        # Validated RDD2022 India YOLO dataset (gitignored)
├── frontend/                       # React + Vite + TypeScript dashboard
├── ml/                             # Inference, prioritisation, association, training, evaluation
├── models/                         # Base COCO yolov8n.pt weights (transfer learning init only)
├── runs/                           # Training & evaluation outputs (gitignored; contains smoke_test/)
├── scripts/                        # Extraction, XML audit, conversion, split & validation scripts
├── tests/                          # 10 unit & integration test suites
├── .env.example                    # Environment configuration template
├── .gitignore                      # Excludes venv, node_modules, .env, DB, datasets, weights
├── DATASET_SETUP_GUIDE.md          # RDD2022 download & extraction guide
├── DATASET_VALIDATION_REPORT.md    # Audited India dataset & SHA-256 leakage report
├── IMPLEMENTATION_STATUS.md        # Honest component-by-component readiness matrix
├── MODEL_TRAINING_GUIDE.md         # Training configs & 1-epoch smoke-test metrics
├── PROJECT_AUDIT_REPORT.md         # Complete technical audit report
├── TEST_REPORT.md                  # Full pytest & frontend check results
├── requirements.txt                # Pinned Python dependencies
└── start_*.ps1                     # Windows PowerShell launch scripts
```

---

## Installation & Setup (Windows)

### 1. Backend Setup
```powershell
cd C:\Users\Lenovo\Downloads\Capstone_RoadSenseAI-main\Capstone_RoadSenseAI-main
..\venv\Scripts\pip.exe install -r requirements.txt
Copy-Item .env.example .env   # Optional: customize weights path or ports
```

### 2. Frontend Setup
```powershell
cd frontend
npm install
npm run build
cd ..
```

### 3. Run Locally
```powershell
# Start both backend (port 8000) and frontend (port 5173)
powershell -ExecutionPolicy Bypass -File .\start_all.ps1
```
- **Frontend Dashboard:** http://localhost:5173
- **Backend API:** http://localhost:8000
- **Swagger UI:** http://localhost:8000/docs

---

## Dataset Preparation & Validation

The India subset of RDD2022 has already been extracted, converted, split (`seed=42`), and validated in `dataset/roadsense_yolo/` (`4,654` train / `998` val / `998` test = `6,650` images, `6,073` boxes, `0` cross-split SHA-256 leaks). See [DATASET_SETUP_GUIDE.md](DATASET_SETUP_GUIDE.md) and [DATASET_VALIDATION_REPORT.md](DATASET_VALIDATION_REPORT.md).

```powershell
# Read-only availability & validation checks
..\venv\Scripts\python.exe scripts/check_dataset_availability.py
..\venv\Scripts\python.exe scripts/validate_dataset.py --dataset dataset\roadsense_yolo
```

---

## Model Training & Inference Instructions

See [MODEL_TRAINING_GUIDE.md](MODEL_TRAINING_GUIDE.md) for full details and recorded 1-epoch smoke-test results (`runs/smoke_test/weights/best.pt`, `val mAP50 = 0.01657`, `test mAP50 = 0.014159`).

```powershell
# Train YOLOv8n on the validated 4-class dataset (CUDA GPU recommended)
..\venv\Scripts\python.exe ml/train.py --experiment random_split --batch 8

# Evaluate on the 998-image test split
..\venv\Scripts\python.exe ml/evaluate.py --weights runs/random_split/weights/best.pt --data config/datasets/random_split.yaml --split test --device auto --out runs/random_split/test_metrics.json
```

**Note on Model Availability:** `models/yolov8n.pt` is an 80-class COCO model and is **never** used for road-damage inference. Until a multi-epoch 4-class `best.pt` is placed at `runs/random_split/weights/best.pt` (or configured via `ROADSENSE_WEIGHTS` in `.env`), `POST /api/detect` returns `HTTP 503`.

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Service, SQLite DB, model load status, compute device |
| `GET` | `/api/model/status` | Model availability, architecture, class map, checkpoint metadata |
| `GET` | `/api/model/info` | Alias for model metadata |
| `POST` | `/api/detect` | Upload JPG/JPEG/PNG for 4-class YOLO inference & prioritisation |
| `POST` | `/api/detect/video` | Upload MP4/AVI/MOV/MKV (max 50 MB) for sampled frame inference & track-deduplicated prioritisation |
| `GET` | `/api/detections` | List stored detections/inspections with filters |
| `GET` / `POST` | `/api/inspections` | List or create inspection records |
| `GET` / `PATCH` / `DELETE` | `/api/inspections/{id}` | Retrieve, update review notes/status, or delete inspection |
| `GET` | `/api/analytics/summary` | Aggregate counts, priority & class breakdowns |
| `GET/PUT` | `/api/inspections/{id}/review` | Revision-controlled inspector review workflow |
| `GET` | `/api/datasets/reviewed/export` | Export reviewed inspections as YOLO `.zip` |
| `GET` | `/api/files/{folder}/{filename}` | Safe static file retrieval (`originals`, `annotated`, `frames`) |

---

## Testing Instructions

```powershell
# Python unit & integration tests
..\venv\Scripts\python.exe -m pytest -v

# Frontend TypeScript & production bundle check
cd frontend; npx tsc --noEmit; npm run build
```

---

## Current Limitations

1. **No Production-Quality Trained Model Yet:** Only a 1-epoch CPU smoke test (`runs/smoke_test/weights/best.pt`, `test mAP50 = 0.014159`) exists; full multi-epoch training requires GPU compute (`torch` in `venv` is CPU-only, and 1 CPU epoch took ~108.9 min).
2. **Video Inference Verified with Mocked Detector Only:** `RoadDamageDetector.predict_video()`, `POST /api/detect/video`, and the React Video Inspection UI are implemented and verified with synthetic OpenCV video clips and mocked 4-class detections, not yet with a multi-epoch trained RoadSense model.
3. **India-Only Dataset & Class Imbalance:** Only the India RDD2022 subset is extracted (`D10` has only `63` boxes), and India lacks scene/route metadata for grouped splitting (`dataset/roadsense_yolo_grouped/` absent).
4. **Browser E2E Unverified:** Frontend TypeScript check and Vite production build pass, while interactive Chrome DevTools testing was not run.
