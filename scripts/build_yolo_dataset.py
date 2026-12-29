"""Convert RDD2022 Pascal VOC XML annotations into a 4-class YOLO dataset with rejection auditing."""
import argparse
import csv
import hashlib
import math
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

TARGET_MAP = {"D00": 0, "D10": 1, "D20": 2, "D40": 3}


def _parse_box(obj: ET.Element, width: int, height: int) -> tuple[float, float, float, float] | None:
    bnd = obj.find("bndbox")
    if bnd is None:
        return None
    try:
        xmin = float(bnd.findtext("xmin", ""))
        ymin = float(bnd.findtext("ymin", ""))
        xmax = float(bnd.findtext("xmax", ""))
        ymax = float(bnd.findtext("ymax", ""))
    except ValueError:
        return None
    if not all(math.isfinite(v) for v in (xmin, ymin, xmax, ymax)):
        return None
    if not (0 <= xmin < xmax <= width and 0 <= ymin < ymax <= height):
        return None
    return ((xmin + xmax) / 2.0 / width, (ymin + ymax) / 2.0 / height, (xmax - xmin) / width, (ymax - ymin) / height)


def _write_data_yaml(output: Path) -> None:
    (output / "data.yaml").write_text(
        f"path: {output.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n\n"
        "nc: 4\n"
        "names:\n"
        "  0: D00\n"
        "  1: D10\n"
        "  2: D20\n"
        "  3: D40\n",
        encoding="utf-8",
    )


def build_dataset(source: Path, output: Path, audit_only: bool = False) -> None:
    output.mkdir(parents=True, exist_ok=True)
    eligible: list[dict] = []
    excluded: list[dict] = []

    if not audit_only:
        for split in ("train", "val", "test"):
            (output / "images" / split).mkdir(parents=True, exist_ok=True)
            (output / "labels" / split).mkdir(parents=True, exist_ok=True)
        _write_data_yaml(output)

    for xml_path in sorted(source.rglob("annotations/xmls/*.xml")):
        split_dir = xml_path.parents[2]
        split = split_dir.name
        country = split_dir.parent.name
        img_candidates = [p for ext in (".jpg", ".jpeg", ".png") if (p := split_dir / "images" / f"{xml_path.stem}{ext}").is_file()]
        img_name = img_candidates[0].name if img_candidates else f"{xml_path.stem}.jpg"

        try:
            root = ET.parse(xml_path).getroot()
        except ET.ParseError:
            excluded.append({"Country": country, "Image": img_name, "Reason": "Malformed XML"})
            continue

        size_el = root.find("size")
        width = int(float(size_el.findtext("width", "0"))) if size_el is not None else 0
        height = int(float(size_el.findtext("height", "0"))) if size_el is not None else 0

        target_boxes = []
        non_target_count = 0
        invalid_box = False

        for obj in root.findall("object"):
            name = obj.findtext("name", "").strip()
            if name in TARGET_MAP:
                box = _parse_box(obj, width, height) if width > 0 and height > 0 else None
                if box is None:
                    invalid_box = True
                    break
                target_boxes.append((TARGET_MAP[name], *box))
            elif name:
                non_target_count += 1

        if invalid_box:
            excluded.append({"Country": country, "Image": img_name, "Reason": "Invalid target bounding box"})
            continue
        if target_boxes and non_target_count > 0:
            excluded.append({"Country": country, "Image": img_name, "Reason": "Mixed target and non-target labels"})
            continue
        if not target_boxes and non_target_count > 0:
            excluded.append({"Country": country, "Image": img_name, "Reason": "Non-target labels only"})
            continue

        prepared_name = f"{country}_{split}_{img_name}"
        source_sha = hashlib.sha256(img_candidates[0].read_bytes()).hexdigest() if img_candidates else ""
        eligible.append({
            "Country": country,
            "Original Image": img_name,
            "Prepared Image": prepared_name,
            "Split": split,
            "Proposed Split": split,
            "Target Objects": len(target_boxes),
            "Source SHA256": source_sha,
            "Source XML": xml_path.relative_to(source).as_posix(),
        })

        if not audit_only and img_candidates:
            target_split = split if split in {"train", "val", "test"} else "train"
            img_dest = output / "images" / target_split / prepared_name
            lbl_dest = output / "labels" / target_split / f"{Path(prepared_name).stem}.txt"
            img_dest.parent.mkdir(parents=True, exist_ok=True)
            lbl_dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(img_candidates[0], img_dest)
            lines = [f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for c, x, y, w, h in target_boxes]
            lbl_dest.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    manifest_fields = (
        "Country",
        "Original Image",
        "Prepared Image",
        "Split",
        "Proposed Split",
        "Target Objects",
        "Source SHA256",
        "Source XML",
    )
    manifest_name = "eligible_images.csv" if audit_only else "dataset_manifest.csv"
    with (output / manifest_name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=manifest_fields)
        writer.writeheader()
        writer.writerows(eligible)

    with (output / "excluded_images.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("Country", "Image", "Reason"))
        writer.writeheader()
        writer.writerows(excluded)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    build_dataset(args.source, args.output, args.audit_only)
