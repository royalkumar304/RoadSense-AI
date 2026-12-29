# RDD2022 Dataset Setup Guide (Windows)

This guide explains how to legitimately obtain, verify, extract, convert, and validate the **RDD2022 (Multi-National Road Damage Dataset, CRDDC'2022)** for **RoadSense AI** without fabricating data or risking train/test leakage.

---

## 1. Verified Official Dataset Sources

| Source | Status (Checked 2026-12-04) | URL | Notes |
|---|---|---|---|
| **Figshare Official Archive (Primary)** | **Available** (`api.figshare.com` HTTP `200`) | https://figshare.com/articles/dataset/RDD2022_-_The_multi-national_Road_Damage_Dataset_released_through_CRDDC_2022/21431547 | DOI: `10.6084/m9.figshare.21431547.v1`. Hosts the complete dataset archive `RDD2022_released_through_CRDDC2022.zip`. |
| **GitHub Official Repository** | **Available** (HTTP `200`) | https://github.com/sekilab/RoadDamageDetector | Official documentation, citation, and dataset overview. |
| **Legacy AWS S3 Mirrors (`bigdatacup.s3.ap-northeast-1.amazonaws.com`)** | **Unavailable** (HTTP `403 Forbidden`) | Listed in `sekilab/RoadDamageDetector` README | Both `RDD2022.zip` and `RDD2022_<Country>.zip` S3 links returned `HTTP 403` during verification. Use **Figshare** instead. |

### Complete Archive vs. Country-Wise Download
- On **Figshare**, the dataset is distributed as a **single complete archive**: `RDD2022_released_through_CRDDC2022.zip` (`13,264,172,619` bytes ≈ `12.35 GiB`).
- Because the country-specific S3 mirrors currently return `HTTP 403`, download the complete archive from Figshare. Once downloaded, you may extract either **all 7 subsets** (`China_Drone`, `China_MotorBike`, `Czech`, `India`, `Japan`, `Norway`, `United_States`) or **select specific country folders** (for example, extracting all countries except `Norway`, which accounts for ~9.9 GB of the archive) using `tar` or 7-Zip.

---

## 2. Verified Disk Space Requirements

Verified archive size from Figshare metadata:
- **`RDD2022_released_through_CRDDC2022.zip`:** `13,264,172,619` bytes (`12.35 GiB` / `13.26 GB`)
- **Extracted `raw_rdd2022/` folder:** ~`13–14 GB`
- **Converted YOLO copy (`dataset/converted_rdd/`):** up to ~`13 GB` (labeled `train/` images only)
- **Split YOLO dataset (`dataset/roadsense_yolo_grouped/` and/or `dataset/roadsense_yolo/`):** up to ~`13 GB` per dataset copy

**Recommended free space on Windows (`C:`):**
- **Minimum:** **30 GB** free (if you delete the `.zip` after extraction and remove `dataset/converted_rdd` after building `roadsense_yolo_grouped`).
- **Comfortable (all copies kept):** **45–55 GB** free.

---

## 3. Exact Download Steps (Windows)

> **Important:** Automated CLI downloads to `ndownloader.figshare.com` may return HTTP `403` without a browser session. Download via a standard web browser.

1. Open the official Figshare dataset page in Chrome/Edge:  
   `https://figshare.com/articles/dataset/RDD2022_-_The_multi-national_Road_Damage_Dataset_released_through_CRDDC_2022/21431547`
2. Locate **`RDD2022_released_through_CRDDC2022.zip`** (`12.35 GB`) and click **Download**.
3. Save the zip outside deeply nested folders if possible (for example, `C:\Users\Lenovo\Downloads\RDD2022_released_through_CRDDC2022.zip`).
4. Verify archive integrity (MD5) in PowerShell after download completes:
   ```powershell
   Get-FileHash "C:\Users\Lenovo\Downloads\RDD2022_released_through_CRDDC2022.zip" -Algorithm MD5
   ```
   Expected MD5 (from Figshare metadata):
   ```text
   B62BD51D2FFCFAA76C60F234F0CC2BB3
   ```

---

## 4. Extraction Instructions (Windows)

> **Do NOT use PowerShell 5.1 `Expand-Archive` on a 13 GB zip file** — .NET ZipArchive in Windows PowerShell 5.1 can fail or hang on archives larger than 2–4 GB. Use Windows built-in `tar.exe` or **7-Zip**.

### Option A: Windows Built-in `tar` (Recommended)
```powershell
cd C:\Users\Lenovo\Downloads\Capstone_RoadSenseAI-main\Capstone_RoadSenseAI-main
New-Item -ItemType Directory -Force -Path dataset\raw_rdd2022 | Out-Null
tar -xf "C:\Users\Lenovo\Downloads\RDD2022_released_through_CRDDC2022.zip" -C dataset\raw_rdd2022
```

*(Optional — to extract only specific countries and skip the 9.9 GB `Norway` subset:)*
```powershell
tar -xf "C:\Users\Lenovo\Downloads\RDD2022_released_through_CRDDC2022.zip" -C dataset\raw_rdd2022 RDD2022/Japan RDD2022/India RDD2022/Czech RDD2022/United_States RDD2022/China_Drone RDD2022/China_MotorBike
```

### Option B: 7-Zip
Right-click `RDD2022_released_through_CRDDC2022.zip` → **7-Zip** → **Extract Here** or **Extract to `dataset\raw_rdd2022\`**.

---

## 5. Expected Folder Structures

### A. Official Raw RDD2022 Structure (from `Directory_Structure_CRDDC_RDD2022.txt`)
Inside `RDD2022_released_through_CRDDC2022.zip`, the top-level folder is `RDD2022\`:

```text
dataset/raw_rdd2022/
└── RDD2022/
    ├── China_Drone/
    │   └── train/
    │       ├── annotations/xmls/*.xml
    │       └── images/*.jpg
    ├── China_MotorBike/
    │   ├── test/images/*.jpg          # Unlabeled challenge test images
    │   └── train/
    │       ├── annotations/xmls/*.xml
    │       └── images/*.jpg
    ├── Czech/
    │   ├── test/images/*.jpg
    │   └── train/{annotations/xmls/*.xml, images/*.jpg}
    ├── India/
    │   ├── test/images/*.jpg
    │   └── train/{annotations/xmls/*.xml, images/*.jpg}
    ├── Japan/
    │   ├── test/images/*.jpg
    │   └── train/{annotations/xmls/*.xml, images/*.jpg}
    ├── Norway/
    │   ├── test/images/*.jpg
    │   └── train/{annotations/xmls/*.xml, images/*.jpg}
    └── United_States/
        ├── test/images/*.jpg
        └── train/{annotations/xmls/*.xml, images/*.jpg}
```

> **Note:** In RDD2022, only `train/` includes Pascal VOC `.xml` annotations for the 4 RoadSense classes (`D00`, `D10`, `D20`, `D40`). The raw `test/images/` folders contain unlabeled challenge images, so `scripts/build_yolo_dataset.py` converts all labeled `train/` samples and `scripts/prepare_splits.py` creates leakage-free `train`, `val`, and `test` splits from them.

### B. Prepared RoadSense YOLO Structure
After conversion and splitting, `dataset/roadsense_yolo/` and `dataset/roadsense_yolo_grouped/` must look like:

```text
dataset/roadsense_yolo_grouped/
├── data.yaml
├── dataset_manifest.csv
├── images/
│   ├── train/*.jpg
│   ├── val/*.jpg
│   └── test/*.jpg
└── labels/
    ├── train/*.txt
    ├── val/*.txt
    └── test/*.txt
```

---

## 6. Dataset Availability, Conversion & Validation Commands

Run all commands from:
`C:\Users\Lenovo\Downloads\Capstone_RoadSenseAI-main\Capstone_RoadSenseAI-main`

### Step 1: Read-Only Availability Check
Check what raw or prepared datasets exist before converting or training:
```powershell
..\venv\Scripts\python.exe scripts/check_dataset_availability.py --raw-dir dataset\raw_rdd2022\RDD2022
```

### Step 2: Audit Raw XMLs Without Copying Files (Optional Dry-Run)
```powershell
..\venv\Scripts\python.exe scripts/build_yolo_dataset.py --source dataset\raw_rdd2022\RDD2022 --output dataset\audit_report --audit-only
```

### Step 3: Convert Raw RDD2022 XMLs to 4-Class YOLO Format (`D00`, `D10`, `D20`, `D40`)
```powershell
..\venv\Scripts\python.exe scripts/build_yolo_dataset.py --source dataset\raw_rdd2022\RDD2022 --output dataset\converted_rdd
```

### Step 4: Create Leakage-Free Splits (`roadsense_yolo` & `roadsense_yolo_grouped`)
```powershell
..\venv\Scripts\python.exe scripts/prepare_splits.py --converted dataset\converted_rdd --output dataset\roadsense_yolo --mode random --seed 42
..\venv\Scripts\python.exe scripts/prepare_splits.py --converted dataset\converted_rdd --output dataset\roadsense_yolo_grouped --mode grouped --seed 42
```

### Step 5: Validate Image-Label Correspondence, Bounds & Zero Cross-Split Leakage
```powershell
..\venv\Scripts\python.exe scripts/validate_dataset.py --dataset dataset\roadsense_yolo
..\venv\Scripts\python.exe scripts/validate_dataset.py --dataset dataset\roadsense_yolo_grouped
```

### Step 6: Run Dataset Tests & Verify Readiness Before Training
```powershell
..\venv\Scripts\python.exe -m pytest -v tests/test_dataset.py
..\venv\Scripts\python.exe scripts/check_dataset_availability.py --raw-dir dataset\raw_rdd2022\RDD2022
```
Only proceed to training (`..\venv\Scripts\python.exe ml/train.py --experiment grouped_split`) **after** `validate_dataset.py` and `tests/test_dataset.py` pass cleanly.

---

## 7. Common Windows Path Errors & Fixes

1. **`PathTooLongException` / `FileNotFoundError` during extraction (`MAX_PATH` 260 chars):**
   - Extracting inside deeply nested `Downloads\Capstone_RoadSenseAI-main\Capstone_RoadSenseAI-main\...` can approach Windows' legacy 260-character path limit.
   - **Fix:** Either enable Win32 Long Paths (`HKLM\SYSTEM\CurrentControlSet\Control\FileSystem\LongPathsEnabled = 1`) or extract the raw zip to a short path such as `C:\datasets\RDD2022` and pass `--source C:\datasets\RDD2022`.
2. **Double-nested `RDD2022\RDD2022\` directory:**
   - Extracting `RDD2022_released_through_CRDDC2022.zip` into `dataset\raw_rdd2022` creates `dataset\raw_rdd2022\RDD2022\<Country>`.
   - **Fix:** Point `--source` directly at the folder containing the country directories (`dataset\raw_rdd2022\RDD2022`). Note that `build_yolo_dataset.py` uses `rglob("annotations/xmls/*.xml")`, so it handles the nested `RDD2022` root safely, but pointing directly to it keeps paths clean.
3. **`Expand-Archive` fails or stalls on 13 GB zip:**
   - Windows PowerShell 5.1 `Expand-Archive` cannot reliably extract multi-gigabyte archives.
   - **Fix:** Always use `tar -xf` or 7-Zip.
4. **Spaces in Windows paths:**
   - Always quote paths containing spaces in PowerShell (`"C:\path with spaces\..."`).
5. **Backslashes vs. forward slashes in YOLO `data.yaml`:**
   - Ultralytics expects POSIX forward slashes or properly resolved paths in `data.yaml`. `scripts/build_yolo_dataset.py` and `scripts/prepare_splits.py` automatically write `.as_posix()` paths in `data.yaml`.
