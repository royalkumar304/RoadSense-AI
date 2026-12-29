"""Build leakage-free grouped (or random) train/val/test YOLO splits with SHA-256 deduplication."""
import argparse
import csv
import hashlib
import random
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from scripts.build_yolo_dataset import _write_data_yaml


def infer_scene_group(country: str, original_image: str, image_sha: str) -> str:
    """Group sequential frames by capture prefix/date while isolating identical hashes."""
    stem = Path(original_image).stem
    prefix = re.sub(r"[_-]?\d+$", "", stem)
    if prefix and prefix != stem:
        return f"{country}:{prefix}"
    return f"{country}:sha:{image_sha[:16]}"


def prepare_splits(
    converted_root: Path,
    output_root: Path,
    mode: str = "grouped",
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, int]:
    """Create train/val/test splits from a converted dataset, preventing hash/group leakage."""
    if mode not in {"grouped", "random"}:
        raise ValueError("mode must be 'grouped' or 'random'")
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output_root}")

    manifest_path = converted_root / "dataset_manifest.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")

    with manifest_path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))

    seen_hashes: set[str] = set()
    items: list[dict] = []
    duplicates = 0

    for row in rows:
        orig_split = row.get("Proposed Split") or row.get("Split") or "train"
        img_name = row["Prepared Image"]
        src_img = converted_root / "images" / orig_split / img_name
        src_lbl = converted_root / "labels" / orig_split / f"{Path(img_name).stem}.txt"
        if not src_img.is_file():
            raise FileNotFoundError(f"Missing converted image: {src_img}")
        digest = row.get("Source SHA256") or hashlib.sha256(src_img.read_bytes()).hexdigest()
        if digest in seen_hashes:
            duplicates += 1
            continue
        seen_hashes.add(digest)
        group_key = (
            infer_scene_group(row["Country"], row["Original Image"], digest)
            if mode == "grouped"
            else f"item:{digest}"
        )
        items.append({**row, "Source SHA256": digest, "Group": group_key, "_src_img": src_img, "_src_lbl": src_lbl})

    buckets: dict[str, list[dict]] = defaultdict(list)
    for item in items:
        buckets[item["Group"]].append(item)

    if mode == "grouped" and len(items) >= 3:
        largest_group = max(len(v) for v in buckets.values())
        if len(buckets) < 3 or largest_group > len(items) * 0.5:
            raise ValueError(
                f"Cannot reliably infer scene groups for grouped split: {len(items)} images collapsed into "
                f"{len(buckets)} group(s) (largest group has {largest_group} images). "
                "Scene/route metadata is required for grouped splitting; use --mode random instead."
            )

    rng = random.Random(seed)
    groups = list(buckets.keys())
    rng.shuffle(groups)

    total = len(items)
    target_val = max(1, round(total * val_ratio)) if total >= 3 else 0
    target_test = max(1, round(total * test_ratio)) if total >= 3 else 0

    counts = {"train": 0, "val": 0, "test": 0}
    assigned: list[tuple[str, dict]] = []
    for g in groups:
        members = buckets[g]
        if counts["test"] < target_test:
            split = "test"
        elif counts["val"] < target_val:
            split = "val"
        else:
            split = "train"
        for m in members:
            assigned.append((split, m))
            counts[split] += 1

    for split in ("train", "val", "test"):
        (output_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_root / "labels" / split).mkdir(parents=True, exist_ok=True)
    _write_data_yaml(output_root)

    manifest_out = []
    for split, m in assigned:
        dst_img = output_root / "images" / split / m["Prepared Image"]
        dst_lbl = output_root / "labels" / split / f"{Path(m['Prepared Image']).stem}.txt"
        shutil.copy2(m["_src_img"], dst_img)
        if m["_src_lbl"].is_file():
            shutil.copy2(m["_src_lbl"], dst_lbl)
        else:
            dst_lbl.write_text("", encoding="utf-8")
        manifest_out.append({
            "Country": m["Country"],
            "Original Image": m["Original Image"],
            "Prepared Image": m["Prepared Image"],
            "Split": m["Split"],
            "Proposed Split": split,
            "Target Objects": m["Target Objects"],
            "Source SHA256": m["Source SHA256"],
            "Group": m["Group"],
        })

    fieldnames = ("Country", "Original Image", "Prepared Image", "Split", "Proposed Split", "Target Objects", "Source SHA256", "Group")
    with (output_root / "dataset_manifest.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest_out)

    return {**counts, "duplicates_removed": duplicates}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--converted", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=["grouped", "random"], default="grouped")
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    print(prepare_splits(parser.parse_args().converted, parser.parse_args().output, parser.parse_args().mode,
                         parser.parse_args().val_ratio, parser.parse_args().test_ratio, parser.parse_args().seed))
