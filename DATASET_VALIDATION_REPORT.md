# RoadSense AI — Dataset Validation Report

**Date:** 2026-12-29  
**Source Archive:** `C:\Users\Lenovo\Downloads\RDD2022_released_through_CRDDC2022.zip` (`13,264,172,619` bytes, MD5 `B62BD51D2FFCFAA76C60F234F0CC2BB3`)  
**Extracted Subset:** `dataset/raw_rdd2022/RDD2022/India`  
**Prepared YOLO Dataset:** `dataset/roadsense_yolo`

---

## 1. Raw India Dataset Integrity (`scripts/audit_rdd_annotations.py`)

| Check | Result |
|---|---|
| Labeled Train Images (`train/images/*.jpg`) | `7,706` |
| Train XML Annotations (`train/annotations/xmls/*.xml`) | `7,706` |
| Official Unlabeled Test Images (`test/images/*.jpg`) | `1,959` (kept separate; no labels fabricated) |
| Missing Image / Missing XML Pairs | `0` / `0` |
| Malformed XMLs / Corrupt JPGs | `0` / `0` |
| Image Resolution & Dimension Mismatches | All `720 × 720`, `0` mismatches |
| Invalid / Inverted / Out-of-Bounds Boxes | `0` |
| Duplicate Image SHA-256 Hashes | `0` |
| Empty Annotation XMLs (Negative Scenes) | `3,921` |
| Mixed Target + Non-Target XMLs (Excluded) | `494` |
| Non-Target-Only XMLs (Excluded) | `562` |

### Non-Target / Unknown XML Labels Audited
All non-target labels (`D44`: `1,062`, `D01`: `179`, `D43`: `57`, `D11`: `45`, `D50`: `28`, `D0w0`: `1`) were explicitly excluded via `dataset/roadsense_yolo/excluded_images.csv` rather than silently dropping boxes inside mixed images.

---

## 2. Validated YOLO Dataset (`scripts/validate_dataset.py`)

- **YAML Schema (`dataset/roadsense_yolo/data.yaml` & `config/datasets/random_split.yaml`):**
  - `nc: 4`
  - `names: {0: D00, 1: D10, 2: D20, 3: D40}`
  - Verified with `ultralytics.data.utils.check_det_dataset()`.
- **Cross-Split SHA-256 Leakage Check:**
  - `train_val`: `0`
  - `train_test`: `0`
  - `val_test`: `0`

### Split & Class Distribution (`6,650` Images, `6,073` Bounding Boxes)

| Split | Images | Negative Images | `D00` (0) | `D10` (1) | `D20` (2) | `D40` (3) | Total Boxes |
|---|---:|---:|---:|---:|---:|---:|---:|
| `train` | `4,654` | `2,744` | `986` | `43` | `1,145` | `2,099` | `4,273` |
| `val` | `998` | `601` | `236` | `12` | `240` | `367` | `855` |
| `test` | `998` | `576` | `197` | `8` | `250` | `490` | `945` |
| **Total** | **`6,650`** | **`3,921`** | **`1,419`** | **`63`** | **`1,635`** | **`2,956`** | **`6,073`** |

---

## 3. Limitations
1. **Severe Class Imbalance on `D10`:** Only `63` `D10` (Transverse Crack) bounding boxes exist across the eligible India pool (`8` in `test`).
2. **No Scene Grouping Metadata:** India's sequential IDs (`India_000000`–`India_009891`) and XMLs lack GPS/video sequence tags, so `roadsense_yolo_grouped` was not fabricated (`scripts/prepare_splits.py --mode grouped` rejects single-group collapse).
