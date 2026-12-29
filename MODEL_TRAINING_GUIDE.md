# RoadSense AI — Model Training & Evaluation Guide

**Dataset:** `dataset/roadsense_yolo` (`6,650` validated RDD2022 India images, `6,073` bounding boxes)  
**Classes:** `0: D00` (Longitudinal Crack), `1: D10` (Transverse Crack), `2: D20` (Alligator Crack), `3: D40` (Pothole)

---

## 1. Prerequisites & Configuration

- **Dataset Validation (must pass before training):**
  ```powershell
  cd C:\Users\Lenovo\Downloads\Capstone_RoadSenseAI-main\Capstone_RoadSenseAI-main
  ..\venv\Scripts\python.exe scripts/validate_dataset.py --dataset dataset\roadsense_yolo
  ```
- **Training Configuration (`config/experiments.json` + `ml/train.py`):**
  - Base weights for transfer learning: `models/yolov8n.pt` (`3,157,200` COCO parameters; head replaced with 4 classes during training).
  - Defaults: `epochs=50`, `imgsz=640`, `batch=16` (Ultralytics `nbs=64` gradient accumulation), `optimizer=AdamW`, `lr0=0.001`, `seed=42`, `deterministic=True`, `cache=False`, `save=True`.
  - CPU support: `ml/train.py` resolves `device: "auto"` to `"cpu"`, sets `amp=False`, and caps `workers <= 2` when CUDA is unavailable.

---

## 2. Recorded 1-Epoch CPU Smoke-Test Baseline (`runs/smoke_test`)

> **Important Disclaimer:** The metrics below come from a **1-epoch CPU smoke test** (`ml/train.py --experiment random_split --epochs 1 --batch 8 --imgsz 640 --name smoke_test`) used solely to verify the end-to-end training and checkpointing pipeline. They do **not** represent production model accuracy.

- **Environment:** Python `3.14.6`, PyTorch `2.15.0+cpu`, Ultralytics `8.4.226`, 12th Gen Intel Core i5-12450H CPU
- **Training Duration:** `6,532.55s` (~108.9 minutes for 1 epoch on `4,654` train images)
- **Checkpoints Saved:** `runs/smoke_test/weights/best.pt` and `last.pt` (`6,502,314` bytes each, `4` classes `{0: 'D00', 1: 'D10', 2: 'D20', 3: 'D40'}`)
- **Validation Metrics (`runs/smoke_test/results.csv`, Epoch 1):**
  - Precision: `0.00169`, Recall: `0.5336`, mAP50: **`0.01657`**, mAP50-95: `0.00455`
- **Held-Out Test Metrics (`runs/smoke_test/test_metrics.json`, `998` images / `945` instances, CPU `device=cpu`, `workers=0`):**

| Class | Precision | Recall | F1 | AP50 | AP50-95 |
|---|---:|---:|---:|---:|---:|
| **All (`945` boxes)** | `0.001753` | `0.531006` | `0.003495` | **`0.014159`** | `0.003558` |
| `D00` (`197` boxes) | `0.002122` | `0.563452` | `0.004228` | `0.008907` | `0.002055` |
| `D10` (`8` boxes) | `0.0` | `0.0` | `0.0` | `0.0` | `0.0` |
| `D20` (`250` boxes) | `0.002573` | `0.832` | `0.005131` | `0.023738` | `0.006102` |
| `D40` (`490` boxes) | `0.002318` | `0.728571` | `0.004622` | `0.02399` | `0.006073` |

- **Measured CPU Evaluation Speed:** `4.697 ms` preprocess + `262.01 ms` inference + `8.794 ms` postprocess per image.

---

## 3. Running Full Training & Evaluation

Because 1 epoch took `6,532.55s` on CPU, **CUDA GPU hardware is strongly recommended** for full 50-epoch training:

```powershell
# 1. Train 50 epochs (automatically uses GPU 0 if CUDA PyTorch is installed, else CPU)
..\venv\Scripts\python.exe ml/train.py --experiment random_split --batch 8

# 2. Resume an interrupted run without changing hyperparameters
..\venv\Scripts\python.exe ml/train.py --experiment random_split --resume

# 3. Evaluate best.pt on the held-out test split (998 images)
..\venv\Scripts\python.exe ml/evaluate.py --weights runs/random_split/weights/best.pt --data config/datasets/random_split.yaml --split test --device auto --out runs/random_split/test_metrics.json
```

Once `runs/random_split/weights/best.pt` exists from a completed multi-epoch run, `backend/app.py` automatically detects and loads it at startup (or set `ROADSENSE_WEIGHTS` in `.env`).
