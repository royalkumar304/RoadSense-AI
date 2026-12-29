# RoadSense AI — Dataset Setup Report (RDD2022 India)

**Generated:** 2026-12-04  
**Project Root:** `C:\Users\Lenovo\Downloads\Capstone_RoadSenseAI-main\Capstone_RoadSenseAI-main`

---

## 1. Source Archive Verification

- **Outer Archive Path:** `C:\Users\Lenovo\Downloads\RDD2022_released_through_CRDDC2022.zip`
- **Archive Size:** `13,264,172,619` bytes (~`12.35 GiB`)
- **Verified MD5:** `B62BD51D2FFCFAA76C60F234F0CC2BB3` (matches official Figshare MD5 `b62bd51d2ffcfaa76c60f234f0cc2bb3`)
- **Nested Countries Present in Outer Archive:** `China_Drone.zip`, `China_MotorBike.zip`, `Czech.zip`, `India.zip`, `Japan.zip`, `Norway.zip`, `United_States.zip`

---

## 2. India Subset Extraction

Extracted **only** `RDD2022/India.zip` (`526,709,145` bytes) using `scripts/extract_rdd_country.py` with zip path-traversal protection, CRC-32 `testzip()` verification, and Pillow `Image.verify()` checks. No other countries (including Norway) were extracted, and the original archive was left untouched.

- **Destination:** `dataset/raw_rdd2022/RDD2022/India/`
- **Extracted Files:** `17,371` files
- **Labeled Train Images (`train/images/*.jpg`):** `7,706`
- **XML Annotations (`train/annotations/xmls/*.xml`):** `7,706`
- **Unlabeled Challenge Test Images (`test/images/*.jpg`):** `1,959` (kept separate; no labels fabricated)
- **Total JPGs:** `9,665`
- **Corrupt / Unreadable Images:** `0`

---

## 3. YOLO Conversion & Split Methodology

- **Converter:** `scripts/build_yolo_dataset.py`
  - Mapped the 4 RoadSense classes: `D00 -> 0`, `D10 -> 1`, `D20 -> 2`, `D40 -> 3`.
  - Recorded `Source SHA256` and `Source XML` provenance in `dataset_manifest.csv`.
  - Preserved `3,921` valid negative scenes (0 damage objects).
  - Audited and excluded `494` mixed-label XMLs and `562` non-target-only XMLs into `dataset/roadsense_yolo/excluded_images.csv` (to prevent unlabeled non-target damage/features from poisoning supervision).
  - Resulting eligible supervised pool: **`6,650`** images.
- **Grouped Split Assessment (`scripts/prepare_splits.py --mode grouped`):**
  - **Refused honestly (`ValueError`):** India filenames (`India_000000.jpg` through `India_009891.jpg`) and XMLs contain no GPS, timestamp, route, or sequence metadata. Stripping the numeric suffix collapses all `6,650` images into a single group, so true scene-based grouped splitting cannot be reliably inferred for India alone.
- **Random Split Used (`scripts/prepare_splits.py --mode random --seed 42`):**
  - Target: `dataset/roadsense_yolo/`
  - Deterministic seed `42` across the `6,650` unique SHA-256 eligible images:
    - **Train:** `4,654` images
    - **Val:** `998` images
    - **Test:** `998` images
    - **Duplicates Removed:** `0`
  - Unlabeled official challenge test images (`1,959`) remain untouched under `dataset/raw_rdd2022/RDD2022/India/test/images/`.
  - Temporary staging folder `dataset/converted_india/` was deleted after building `dataset/roadsense_yolo/`.

---

## 4. Storage Status

- **C: Free Space Before Extraction:** `44.34 GB`
- **C: Free Space After Extraction, Conversion & Cleanup:** `42.57 GB`
- **`dataset/raw_rdd2022/` Size:** `625.34 MB`
- **`dataset/roadsense_yolo/` Size:** `429.93 MB`
