"""Read-only checker for raw RDD2022 archives, prepared YOLO datasets, and training readiness."""
import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RDD2022_COUNTRIES = (
    "China_Drone",
    "China_MotorBike",
    "Czech",
    "India",
    "Japan",
    "Norway",
    "United_States",
)
PREPARED_DATASETS = ("roadsense_yolo", "roadsense_yolo_grouped")


def _count_files(directory: Path, suffixes: tuple[str, ...]) -> int:
    if not directory.is_dir():
        return 0
    return sum(1 for p in directory.iterdir() if p.is_file() and p.suffix.lower() in suffixes)


def inspect_raw_rdd2022(raw_dir: Path) -> dict:
    """Inspect a raw RDD2022 directory strictly read-only."""
    missing: list[str] = []
    countries: dict[str, dict] = {}
    resolved = raw_dir.resolve()
    if not resolved.is_dir():
        return {
            "path": str(resolved),
            "exists": False,
            "countries_present": 0,
            "countries": {},
            "missing": [str(resolved)],
            "ready_for_conversion": False,
        }

    # Support either raw_dir/<Country> or raw_dir/RDD2022/<Country>
    candidate_root = resolved / "RDD2022" if (resolved / "RDD2022").is_dir() else resolved
    present_count = 0
    for country in RDD2022_COUNTRIES:
        c_dir = candidate_root / country
        img_dir = c_dir / "train" / "images"
        xml_dir = c_dir / "train" / "annotations" / "xmls"
        c_missing = []
        if not c_dir.is_dir():
            c_missing.append(str(c_dir))
        if not img_dir.is_dir():
            c_missing.append(str(img_dir))
        if not xml_dir.is_dir():
            c_missing.append(str(xml_dir))

        img_count = _count_files(img_dir, (".jpg", ".jpeg", ".png"))
        xml_count = _count_files(xml_dir, (".xml",))
        if not c_missing and img_count > 0 and xml_count > 0:
            present_count += 1
        elif not c_missing and (img_count == 0 or xml_count == 0):
            c_missing.append(f"Empty train images ({img_count}) or xmls ({xml_count}) in {c_dir}")

        countries[country] = {
            "exists": c_dir.is_dir(),
            "train_images": img_count,
            "train_xmls": xml_count,
            "missing": c_missing,
        }
        missing.extend(c_missing)

    return {
        "path": str(candidate_root),
        "exists": True,
        "countries_present": present_count,
        "countries": countries,
        "missing": missing,
        "ready_for_conversion": present_count > 0,
    }


def inspect_prepared_dataset(ds_root: Path) -> dict:
    """Inspect a prepared YOLO dataset directory strictly read-only."""
    missing: list[str] = []
    resolved = ds_root.resolve()
    if not resolved.is_dir():
        missing.append(str(resolved))
        return {
            "path": str(resolved),
            "exists": False,
            "splits": {},
            "missing": missing,
            "ready_for_training": False,
        }

    for req_file in ("data.yaml", "dataset_manifest.csv"):
        p = resolved / req_file
        if not p.is_file():
            missing.append(str(p))

    splits: dict[str, dict[str, int]] = {}
    for split in ("train", "val", "test"):
        img_dir = resolved / "images" / split
        lbl_dir = resolved / "labels" / split
        if not img_dir.is_dir():
            missing.append(str(img_dir))
        if not lbl_dir.is_dir():
            missing.append(str(lbl_dir))
        imgs = _count_files(img_dir, (".jpg", ".jpeg", ".png"))
        lbls = _count_files(lbl_dir, (".txt",))
        if img_dir.is_dir() and imgs == 0:
            missing.append(f"No images in {img_dir}")
        if lbl_dir.is_dir() and lbls == 0:
            missing.append(f"No labels in {lbl_dir}")
        splits[split] = {"images": imgs, "labels": lbls}

    return {
        "path": str(resolved),
        "exists": True,
        "splits": splits,
        "missing": missing,
        "ready_for_training": len(missing) == 0,
    }


def check_availability(project_root: Path = PROJECT_ROOT, raw_dir: Path | None = None) -> dict:
    """Inspect raw RDD2022, prepared YOLO datasets, and config readiness without writing anything."""
    project_root = Path(project_root).resolve()
    raw_target = Path(raw_dir) if raw_dir is not None else (project_root / "dataset" / "raw_rdd2022" / "RDD2022")
    raw_report = inspect_raw_rdd2022(raw_target)

    prepared_reports = {
        name: inspect_prepared_dataset(project_root / "dataset" / name)
        for name in PREPARED_DATASETS
    }

    configs = {
        rel: (project_root / rel).is_file()
        for rel in (
            "config/experiments.json",
            "config/datasets/random_split.yaml",
            "config/datasets/grouped_split.yaml",
        )
    }

    ready_for_training = any(r["ready_for_training"] for r in prepared_reports.values())
    return {
        "project_root": str(project_root),
        "raw_rdd2022": raw_report,
        "prepared_datasets": prepared_reports,
        "configs": configs,
        "ready_for_conversion": raw_report["ready_for_conversion"],
        "ready_for_training": ready_for_training,
    }


def _print_human_report(report: dict) -> None:
    print("=== RoadSense AI Dataset Availability Check (Read-Only) ===")
    raw = report["raw_rdd2022"]
    print(f"\n[Raw RDD2022] {raw['path']} -> {'FOUND' if raw['exists'] else 'MISSING'}")
    if raw["exists"]:
        print(f"  Countries ready: {raw['countries_present']} / {len(RDD2022_COUNTRIES)}")
        for name, info in raw["countries"].items():
            state = "OK" if not info["missing"] else "MISSING"
            print(f"  - {name:16s} [{state}] images={info['train_images']} xmls={info['train_xmls']}")
    else:
        print(f"  Missing raw directory: {raw['path']}")

    print("\n[Prepared YOLO Datasets]")
    for name, info in report["prepared_datasets"].items():
        state = "READY" if info["ready_for_training"] else "MISSING/INCOMPLETE"
        print(f"  - {name}: {state} ({info['path']})")
        for item in info["missing"]:
            print(f"      missing: {item}")

    print("\n[Configs]")
    for rel, ok in report["configs"].items():
        print(f"  - {rel}: {'OK' if ok else 'MISSING'}")

    print("\n[Summary]")
    print(f"  Ready for conversion : {report['ready_for_conversion']}")
    print(f"  Ready for training   : {report['ready_for_training']}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=None,
        help="Optional path to extracted RDD2022 directory (default: dataset/raw_rdd2022/RDD2022)",
    )
    parser.add_argument("--json", action="store_true", help="Output report as JSON")
    args = parser.parse_args()

    report = check_availability(PROJECT_ROOT, args.raw_dir)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        _print_human_report(report)
    return 0 if report["ready_for_training"] else 1


if __name__ == "__main__":
    sys.exit(main())
