"""Validate a prepared 4-class RoadSense YOLO dataset for integrity, YAML schema, class distribution, and split leakage."""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import cv2
from ultralytics.utils import YAML

EXPECTED_NAMES = {0: "D00", 1: "D10", 2: "D20", 3: "D40"}


def validate_dataset(dataset_root: Path) -> dict:
    dataset_root = Path(dataset_root).resolve()
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_root}")
    for required in ("data.yaml", "dataset_manifest.csv"):
        if not (dataset_root / required).is_file():
            raise FileNotFoundError(f"Missing required file: {dataset_root / required}")

    yaml_data = YAML.load(dataset_root / "data.yaml")
    if not isinstance(yaml_data, dict):
        raise ValueError("data.yaml must parse as a YAML mapping.")
    if yaml_data.get("nc") != 4:
        raise ValueError(f"Expected nc=4 in data.yaml, got {yaml_data.get('nc')}")
    raw_names = yaml_data.get("names")
    if isinstance(raw_names, list):
        parsed_names = {i: str(v) for i, v in enumerate(raw_names)}
    elif isinstance(raw_names, dict):
        parsed_names = {int(k): str(v) for k, v in raw_names.items()}
    else:
        raise ValueError(f"Invalid names mapping in data.yaml: {raw_names}")
    if parsed_names != EXPECTED_NAMES:
        raise ValueError(f"Expected names {EXPECTED_NAMES} in data.yaml, got {parsed_names}")

    with (dataset_root / "dataset_manifest.csv").open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("dataset_manifest.csv is empty.")

    split_hashes: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    split_counts = {"train": 0, "val": 0, "test": 0}
    class_totals: Counter[str] = Counter()
    per_split_classes: dict[str, Counter[str]] = {s: Counter() for s in split_counts}
    negative_images = {"train": 0, "val": 0, "test": 0}
    total_boxes = 0

    for row in rows:
        split = row.get("Proposed Split") or row.get("Split")
        if split not in split_counts:
            raise ValueError(f"Invalid split in manifest: {split}")
        img_name = row["Prepared Image"]
        img_path = dataset_root / "images" / split / img_name
        lbl_path = dataset_root / "labels" / split / f"{Path(img_name).stem}.txt"
        if not img_path.is_file():
            raise FileNotFoundError(f"Missing image: {img_path}")
        if not lbl_path.is_file():
            raise FileNotFoundError(f"Missing label file: {lbl_path}")
        if cv2.imread(str(img_path)) is None:
            raise ValueError(f"Unreadable image: {img_path}")

        digest = hashlib.sha256(img_path.read_bytes()).hexdigest()
        split_hashes[split].add(digest)
        split_counts[split] += 1

        lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if "Target Objects" in row and len(lines) != int(row["Target Objects"]):
            raise ValueError(f"Label count mismatch for {img_name}: manifest={row['Target Objects']}, file={len(lines)}")
        if not lines:
            negative_images[split] += 1
        for ln in lines:
            parts = ln.split()
            if len(parts) != 5:
                raise ValueError(f"Invalid YOLO label format in {lbl_path}")
            cls_id = int(parts[0])
            if cls_id not in EXPECTED_NAMES:
                raise ValueError(f"Invalid class ID {cls_id} in {lbl_path}")
            vals = [float(v) for v in parts[1:]]
            if not all(math.isfinite(v) for v in vals):
                raise ValueError(f"Non-finite coordinate in {lbl_path}")
            if not (0.0 <= vals[0] <= 1.0 and 0.0 <= vals[1] <= 1.0 and 0.0 < vals[2] <= 1.0 and 0.0 < vals[3] <= 1.0):
                raise ValueError(f"Out-of-bounds box in {lbl_path}")
            cls_name = EXPECTED_NAMES[cls_id]
            class_totals[cls_name] += 1
            per_split_classes[split][cls_name] += 1
            total_boxes += 1

    leaks = {
        "train_val": len(split_hashes["train"] & split_hashes["val"]),
        "train_test": len(split_hashes["train"] & split_hashes["test"]),
        "val_test": len(split_hashes["val"] & split_hashes["test"]),
    }
    if any(leaks.values()):
        raise ValueError(f"Cross-split image leakage detected: {leaks}")

    return {
        "dataset": str(dataset_root),
        "data_yaml_valid": True,
        "classes": EXPECTED_NAMES,
        "splits": split_counts,
        "negative_images": negative_images,
        "total_boxes": total_boxes,
        "class_distribution": {name: int(class_totals.get(name, 0)) for name in EXPECTED_NAMES.values()},
        "per_split_class_distribution": {
            s: {name: int(per_split_classes[s].get(name, 0)) for name in EXPECTED_NAMES.values()}
            for s in split_counts
        },
        "leakage_checks": leaks,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    print(json.dumps(validate_dataset(parser.parse_args().dataset), indent=2))
