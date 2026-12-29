# RoadSense AI — Training Configuration Audit

**Date:** 2026-12-04  
**Inspected Files:** `ml/train.py`, `ml/evaluate.py`, `config/experiments.json`, `config/datasets/random_split.yaml`, `config/datasets/grouped_split.yaml`, `dataset/roadsense_yolo/data.yaml`

---

## 1. Training Hyperparameters & Defaults (`config/experiments.json` & Ultralytics `DEFAULT_CFG`)

| Setting | Configured Value (`experiments.json`) | Notes / CLI Override |
|---|---|---|
| `epochs` | `50` | Override via `--epochs <N>` |
| `imgsz` | `640` | Override via `--imgsz <multiple of 32>` |
| `batch` | `16` | Override via `--batch <N>` (or `-1`) |
| Gradient Accumulation (`nbs`) | Ultralytics default `nbs=64` | Not overridden in `train_keys`; at `batch=16` Ultralytics accumulates `4` steps (`nbs / batch`), at `--batch 8` it accumulates `8` steps |
| `optimizer` / `lr0` | `AdamW` / `0.001` | `patience: 15`, `amp: true` (auto-disabled on CPU) |
| `seed` / `deterministic` | `42` / `true` | Reproducible seed enabled |
| `cache` | `false` | Avoids RAM/disk `.npy` image caching |
| `workers` | `4` | Capped to `<= 2` on CPU by `ml/train.py` |
| `save` / `plots` / `val` | `true` / `true` / `true` | Saves `best.pt`, `last.pt`, plots, and validation metrics |

---

## 2. Model Architecture & Pretrained Weights

- **Starting Weights:** `models/yolov8n.pt` (`3,157,200` parameters, COCO 80-class pretrained checkpoint).
- **Role in Training:** Used strictly as initialization weights for transfer learning. During `YOLO("models/yolov8n.pt").train(...)`, Ultralytics replaces the 80-class detection head with a 4-class head matching `data.yaml`.
- **Class Mapping Verification:** Both `config/datasets/random_split.yaml` and `dataset/roadsense_yolo/data.yaml` specify:
  - `nc: 4`
  - `names: {0: D00, 1: D10, 2: D20, 3: D40}`
  - This matches the exact dictionary enforced at inference time in `ml/inference.py:61` (`{0: "D00", 1: "D10", 2: "D20", 3: "D40"}`).

---

## 3. CPU Support, Memory, Disk & Runtime Notes

- **CPU Training Support:** Technically supported by `ml/train.py` (`torch==2.15.0+cpu`, `cuda_available=False`). When CUDA is unavailable, `ml/train.py` resolves `device: "auto"` to `"cpu"`, disables mixed precision (`amp=False`), and caps dataloader workers to `<= 2`.
- **System Memory (`15.73 GB` RAM):** With `cache: false` and `imgsz: 640`, `batch=8` (or `batch=16`) on YOLOv8n fits comfortably in `15.73 GB` RAM.
- **Disk Usage (`42.47 GB` free on `C:`):** Training artifacts (`weights/best.pt`, `weights/last.pt`, `results.csv`, plots, `training_config.json`, `experiment_metadata.json`) under `runs/<run_name>/` take tens of megabytes (typically `< 250 MB` total), well within available free space.
- **Training Duration:** Total wall-clock time is **not** estimated or invented here; actual duration on this CPU-only laptop depends directly on measured per-epoch throughput during the smoke test (`--epochs 1`).

---

## 4. Checkpoint Saving & Resume Functionality

- **Checkpoints:** Ultralytics saves `runs/<run_name>/weights/best.pt` and `runs/<run_name>/weights/last.pt` (`save: true`).
- **Locking & Config Snapshot:** `ml/train.py` acquires a `FileLock` (`runs/<run_name>/.trainer.lock`) and saves `training_config.json` before starting.
- **Resume (`--resume`):** Restores `training_config.json`, rejects overrides (`--epochs`, `--batch`, `--imgsz`, `--workers`), refuses already-finished runs (`experiment_metadata.json` present), validates `optimizer` state and epoch consistency against `results.csv`, and preserves cumulative `training_seconds` via `resume_times.json`. Verified by `tests/test_grouped_training.py::test_resume_restores_original_settings_and_refuses_active_or_finished_runs`.
