"""Prepare pothole adaptation manifests with deduplication, class remapping, and preservation."""
import argparse
import hashlib
import json
import math
import random
import shutil
from pathlib import Path

NAMES = {0: "D00", 1: "D10", 2: "D20", 3: "D40"}
ROOT = Path(__file__).resolve().parents[1]
SUPPLEMENTAL = ROOT / "dataset" / "pothole_supplemental"
OUTPUT = ROOT / "config" / "datasets" / "pothole_adapted"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_boxes(label_path: Path, allowed_classes: set[int]) -> list[tuple[int, float, float, float, float]]:
    boxes: list[tuple[int, float, float, float, float]] = []
    if not label_path.is_file():
        return boxes
    for line in label_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"Expected 5 columns in {label_path}, got {len(parts)}")
        cls_id = int(parts[0])
        if cls_id not in allowed_classes:
            raise ValueError(f"Disallowed class {cls_id} in {label_path}")
        x, y, w, h = (float(v) for v in parts[1:])
        if not all(math.isfinite(v) for v in (x, y, w, h)):
            raise ValueError(f"Non-finite coordinate in {label_path}")
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
            raise ValueError(f"Out-of-range coordinate in {label_path}")
        boxes.append((cls_id, x, y, w, h))
    return boxes


def _collect_pairs(images_dir: Path, labels_dir: Path, source_class: int) -> list[tuple[Path, list[tuple[int, float, float, float, float]]]]:
    pairs = []
    for img in sorted(images_dir.iterdir()):
        if img.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        lbl = labels_dir / f"{img.stem}.txt"
        if not lbl.is_file():
            continue
        boxes = read_boxes(lbl, {source_class})
        if boxes:
            pairs.append((img, boxes))
    return pairs


def prepare(args: argparse.Namespace) -> dict:
    output_dir = Path(OUTPUT)
    summary_path = output_dir / "summary.json"
    if summary_path.exists():
        raise FileExistsError(f"Output already exists: {summary_path}")

    grouped_root = Path(ROOT) / "dataset" / "roadsense_yolo_grouped"
    existing_hashes: set[str] = set()
    rdd_train_d40: list[Path] = []
    rdd_val: list[Path] = []
    rdd_test: list[Path] = []

    for split in ("train", "val", "test"):
        img_dir = grouped_root / "images" / split
        lbl_dir = grouped_root / "labels" / split
        if not img_dir.is_dir():
            continue
        for img in sorted(img_dir.iterdir()):
            if not img.is_file():
                continue
            existing_hashes.add(sha256(img))
            if split == "train":
                lbl = lbl_dir / f"{img.stem}.txt"
                if lbl.is_file() and any(int(line.split()[0]) == 3 for line in lbl.read_text().splitlines() if line.strip()):
                    rdd_train_d40.append(img)
            elif split == "val":
                rdd_val.append(img)
            elif split == "test":
                rdd_test.append(img)

    raw_dir = Path(args.raw)
    candidates = _collect_pairs(raw_dir, raw_dir, args.source_class)
    if getattr(args, "wet_images", None) and getattr(args, "wet_labels", None):
        candidates.extend(_collect_pairs(Path(args.wet_images), Path(args.wet_labels), args.source_class))

    accepted = []
    rejected = []
    seen_supp = set(existing_hashes)
    for img, boxes in candidates:
        digest = sha256(img)
        if digest in seen_supp:
            rejected.append({"image": str(img), "reason": "duplicate"})
            continue
        seen_supp.add(digest)
        accepted.append((img, boxes))

    rng = random.Random(args.seed)
    rng.shuffle(accepted)
    n_total = len(accepted)
    n_val = 1 if n_total >= 3 else 0
    n_test = 1 if n_total >= 4 else 0
    splits = {
        "val": accepted[:n_val],
        "test": accepted[n_val : n_val + n_test],
        "train": accepted[n_val + n_test :],
    }

    prepared_root = Path(SUPPLEMENTAL) / "prepared"
    supp_paths: dict[str, list[Path]] = {"train": [], "val": [], "test": []}
    for split_name, items in splits.items():
        img_out = prepared_root / "images" / split_name
        lbl_out = prepared_root / "labels" / split_name
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)
        for idx, (src_img, boxes) in enumerate(items):
            dst_name = f"supp_{split_name}_{idx}_{src_img.name}"
            dst_img = img_out / dst_name
            shutil.copy2(src_img, dst_img)
            remapped = [f"3 {x} {y} {w} {h}" for _, x, y, w, h in boxes]
            (lbl_out / f"{Path(dst_name).stem}.txt").write_text("\n".join(remapped) + "\n", encoding="utf-8")
            supp_paths[split_name].append(dst_img)

    output_dir.mkdir(parents=True, exist_ok=True)
    train_entries = (
        supp_paths["train"] * args.supp_repeat
        + rdd_train_d40 * args.rdd_d40_repeat
    )
    (output_dir / "train.txt").write_text(
        "\n".join(p.resolve().as_posix() for p in train_entries) + ("\n" if train_entries else ""),
        encoding="utf-8",
    )
    (output_dir / "supplemental_val.txt").write_text(
        "\n".join(p.resolve().as_posix() for p in supp_paths["val"]) + ("\n" if supp_paths["val"] else ""),
        encoding="utf-8",
    )
    (output_dir / "supplemental_test.txt").write_text(
        "\n".join(p.resolve().as_posix() for p in supp_paths["test"]) + ("\n" if supp_paths["test"] else ""),
        encoding="utf-8",
    )
    val_entries = rdd_val + supp_paths["val"]
    test_entries = rdd_test + supp_paths["test"]
    (output_dir / "val.txt").write_text(
        "\n".join(p.resolve().as_posix() for p in val_entries) + ("\n" if val_entries else ""),
        encoding="utf-8",
    )
    (output_dir / "test.txt").write_text(
        "\n".join(p.resolve().as_posix() for p in test_entries) + ("\n" if test_entries else ""),
        encoding="utf-8",
    )
    (output_dir / "data.yaml").write_text(
        f"train: {(output_dir / 'train.txt').resolve().as_posix()}\n"
        f"val: {(output_dir / 'val.txt').resolve().as_posix()}\n"
        f"test: {(output_dir / 'test.txt').resolve().as_posix()}\n"
        "nc: 4\nnames:\n  0: D00\n  1: D10\n  2: D20\n  3: D40\n",
        encoding="utf-8",
    )

    summary = {
        "rejected": rejected,
        "supplemental_counts": {k: len(v) for k, v in supp_paths.items()},
        "train_entries": len(train_entries),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", default=None)
    parser.add_argument("--raw", required=True)
    parser.add_argument("--source-class", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--supp-repeat", type=int, default=2)
    parser.add_argument("--rdd-d40-repeat", type=int, default=2)
    parser.add_argument("--wet-images", type=Path, default=None)
    parser.add_argument("--wet-labels", type=Path, default=None)
    print(json.dumps(prepare(parser.parse_args()), indent=2))
