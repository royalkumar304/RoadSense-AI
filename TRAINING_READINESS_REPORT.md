# RoadSense AI — Training Readiness Report

**Generated:** 2026-12-04  
**Dataset Target:** `dataset/roadsense_yolo` (Validated, `6,650` images)

---

## 1. Environment & Hardware Audit

- **OS:** Windows 11 (`Windows-11-10.0.26300-SP0`)
- **Python Environment:** `C:\Users\Lenovo\Downloads\Capstone_RoadSenseAI-main\venv` (`Python 3.14.6`)
- **PyTorch:** `2.15.0+cpu` (`cuda_available: False`)
- **Ultralytics:** `8.4.226`
- **CPU / RAM:** `12` logical processors, `15.73 GB` system RAM
- **Disk Free (`C:`):** `42.57 GB` (training outputs `best.pt`, `last.pt`, plots, and caches typically require `< 250 MB` for YOLOv8n)

---

## 2. Training & Evaluation Configuration Check

- **`config/experiments.json`:**
  - Base weights: `models/yolov8n.pt` (COCO pretrained starting weights for transfer learning **only** — never used directly as a RoadSense detector).
  - `random_split` points to `config/datasets/random_split.yaml`, verified via Ultralytics `check_det_dataset()`.
  - `device: "auto"`, `seed: 42`, `deterministic: true`, `imgsz: 640`, `batch: 16`, `epochs: 50`, `optimizer: "AdamW"`, `lr0: 0.001`, `save: true`.
- **`ml/train.py`:**
  - Automatically falls back to `device="cpu"` and `amp=False` when CUDA is unavailable, capping dataloader workers on CPU (`<= 2`).
  - Saves `best.pt`, `last.pt`, `training_config.json`, `results.csv`, and `experiment_metadata.json` under `runs/<experiment>/`.
- **`ml/evaluate.py`:**
  - Supports `--device auto` (CPU fallback) and computes precision, recall, F1, `mAP50`, and `mAP50-95` on the held-out `test` split.

---

## 3. Regression & Build Results (Prior to Training)

- **Pytest (`..\venv\Scripts\python.exe -m pytest -v`):** `34 passed, 2 skipped, 3 failed` (`39` collected)
  - `34 passed`: `test_backend_api.py` (3/3), `test_dataset_availability.py` (2/2), `test_dataset_pipeline.py` (3/3), `test_grouped_training.py` (7/7), `test_model_selection.py` (3/3), `test_pothole_adaptation.py` (4/4), `test_review_workflow.py` (9/9), `test_api_integration.py` (3/4).
  - `2 skipped`: `test_inference.py` (awaits trained checkpoint under `runs/`).
  - `3 failed` (expected honest failures until training / multi-country grouped data exist):
    1. `test_api_integration.py::test_full_detect_save_retrieve_delete_flow` — real India test image sent to `POST /api/detect` returned `503` (model unavailable; no trained 4-class checkpoint yet).
    2. `test_dataset.py::test_datasets_and_splits_exist` — missing `dataset/roadsense_yolo_grouped` (`roadsense_yolo` passed).
    3. `test_dataset.py::test_sample_labels_valid_and_manifest_readable` — missing `dataset/roadsense_yolo_grouped/dataset_manifest.csv` (`roadsense_yolo` passed).
- **Frontend Production Build (`npm run build`):** Passed (`✓ built in 2.55s`).

---

## 4. Exact Next Commands to Train & Evaluate

> **Note:** Training on `4,654` images at `640 × 640` on CPU-only PyTorch will take many hours for 50 epochs. Use `--batch 8` on CPU if memory pressure occurs, or run on a CUDA GPU for full 50-epoch runs.

1. **Train YOLOv8n on the validated India `random_split` dataset:**
   ```powershell
   cd C:\Users\Lenovo\Downloads\Capstone_RoadSenseAI-main\Capstone_RoadSenseAI-main
   ..\venv\Scripts\python.exe ml/train.py --experiment random_split --batch 8
   ```
2. **Evaluate the trained `best.pt` on the held-out test split (`998` images):**
   ```powershell
   ..\venv\Scripts\python.exe ml/evaluate.py --weights runs/random_split/weights/best.pt --data config/datasets/random_split.yaml --split test --out runs/random_split/test_metrics.json
   ```
3. **Enable live backend detection:** Once `runs/random_split/weights/best.pt` exists, `backend/app.py` detects it automatically (or set `ROADSENSE_WEIGHTS=runs/random_split/weights/best.pt` in `.env`) and restart the backend.
