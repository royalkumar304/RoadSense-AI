"""Create deterministic grouped pilot train/val image lists using Proposed Split."""
import csv
import random
from pathlib import Path

LIMITS = {"pothole": 1000, "other_damage": 1000, "negative": 500}


def prepare(dataset_root: Path, output_dir: Path, seed: int = 42) -> dict:
    dataset_root = Path(dataset_root)
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")

    buckets: dict[str, list[Path]] = {"pothole": [], "other_damage": [], "negative": []}
    val_paths: list[Path] = []

    manifest = dataset_root / "dataset_manifest.csv"
    with manifest.open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            split = row["Proposed Split"]
            name = row["Prepared Image"]
            img_path = dataset_root / "images" / split / name
            if split == "val":
                val_paths.append(img_path)
            elif split == "train":
                lbl_path = dataset_root / "labels" / "train" / f"{Path(name).stem}.txt"
                lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()] if lbl_path.is_file() else []
                classes = {int(ln.split()[0]) for ln in lines}
                if 3 in classes:
                    buckets["pothole"].append(img_path)
                elif classes:
                    buckets["other_damage"].append(img_path)
                else:
                    buckets["negative"].append(img_path)

    rng = random.Random(seed)
    sampled: list[Path] = []
    for key in ("pothole", "other_damage", "negative"):
        pool = sorted(buckets[key])
        rng.shuffle(pool)
        sampled.extend(pool[: LIMITS[key]])

    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "train.txt").write_text(
        "\n".join(p.as_posix() for p in sampled) + ("\n" if sampled else ""),
        encoding="utf-8",
    )
    (output_dir / "val.txt").write_text(
        "\n".join(p.as_posix() for p in val_paths) + ("\n" if val_paths else ""),
        encoding="utf-8",
    )
    return {"train_images": len(sampled), "val_images": len(val_paths)}
