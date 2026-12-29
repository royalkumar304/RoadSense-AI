"""Read-only XML annotation and image integrity audit for an extracted RDD2022 country subset."""
import argparse
import hashlib
import json
import math
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

TARGET_CLASSES = ("D00", "D10", "D20", "D40")


def audit_country_annotations(country_dir: Path) -> dict:
    country_dir = Path(country_dir).resolve()
    train_img_dir = country_dir / "train" / "images"
    train_xml_dir = country_dir / "train" / "annotations" / "xmls"
    test_img_dir = country_dir / "test" / "images"

    train_images = {p.stem: p for p in sorted(train_img_dir.glob("*")) if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}} if train_img_dir.is_dir() else {}
    train_xmls = {p.stem: p for p in sorted(train_xml_dir.glob("*.xml")) if p.is_file()} if train_xml_dir.is_dir() else {}
    test_images = [p for p in sorted(test_img_dir.glob("*")) if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}] if test_img_dir.is_dir() else []

    images_without_xml = sorted(set(train_images) - set(train_xmls))
    xmls_without_image = sorted(set(train_xmls) - set(train_images))

    malformed_xmls: list[str] = []
    corrupt_images: list[str] = []
    dimension_mismatches: list[dict] = []
    invalid_boxes: list[dict] = []
    empty_annotation_xmls: list[str] = []
    mixed_label_xmls: list[str] = []
    non_target_only_xmls: list[str] = []

    class_counts: Counter[str] = Counter()
    unknown_class_counts: Counter[str] = Counter()
    unknown_class_examples: dict[str, list[str]] = defaultdict(list)
    hash_to_files: dict[str, list[str]] = defaultdict(list)
    widths: list[int] = []
    heights: list[int] = []

    for stem, img_path in sorted(train_images.items()):
        raw_bytes = img_path.read_bytes()
        digest = hashlib.sha256(raw_bytes).hexdigest()
        hash_to_files[digest].append(img_path.name)
        try:
            with Image.open(img_path) as im:
                im.load()
                actual_w, actual_h = im.size
                widths.append(actual_w)
                heights.append(actual_h)
        except Exception as exc:
            corrupt_images.append(f"{img_path.name}: {exc}")
            actual_w, actual_h = 0, 0

        xml_path = train_xmls.get(stem)
        if xml_path is None:
            continue

        try:
            root = ET.parse(xml_path).getroot()
        except ET.ParseError as exc:
            malformed_xmls.append(f"{xml_path.name}: {exc}")
            continue

        size_el = root.find("size")
        xml_w = int(float(size_el.findtext("width", "0"))) if size_el is not None else 0
        xml_h = int(float(size_el.findtext("height", "0"))) if size_el is not None else 0
        if actual_w and actual_h and (xml_w != actual_w or xml_h != actual_h):
            dimension_mismatches.append({
                "file": xml_path.name,
                "xml_size": [xml_w, xml_h],
                "actual_size": [actual_w, actual_h],
            })

        ref_w = actual_w or xml_w
        ref_h = actual_h or xml_h
        objects = root.findall("object")
        if not objects:
            empty_annotation_xmls.append(xml_path.name)
            continue

        has_target = False
        has_unknown = False
        for obj in objects:
            label = obj.findtext("name", "").strip()
            if label in TARGET_CLASSES:
                has_target = True
                class_counts[label] += 1
            else:
                has_unknown = True
                unknown_class_counts[label or "<EMPTY>"] += 1
                if len(unknown_class_examples[label or "<EMPTY>"]) < 5:
                    unknown_class_examples[label or "<EMPTY>"].append(xml_path.name)

            bnd = obj.find("bndbox")
            if bnd is None:
                invalid_boxes.append({"file": xml_path.name, "label": label, "reason": "missing bndbox"})
                continue
            try:
                xmin = float(bnd.findtext("xmin", ""))
                ymin = float(bnd.findtext("ymin", ""))
                xmax = float(bnd.findtext("xmax", ""))
                ymax = float(bnd.findtext("ymax", ""))
            except ValueError:
                invalid_boxes.append({"file": xml_path.name, "label": label, "reason": "non-numeric bndbox"})
                continue
            if not all(math.isfinite(v) for v in (xmin, ymin, xmax, ymax)):
                invalid_boxes.append({"file": xml_path.name, "label": label, "reason": "NaN/Inf coordinate"})
            elif ref_w <= 0 or ref_h <= 0 or not (0 <= xmin < xmax <= ref_w and 0 <= ymin < ymax <= ref_h):
                invalid_boxes.append({
                    "file": xml_path.name,
                    "label": label,
                    "reason": "out-of-bounds or inverted box",
                    "box": [xmin, ymin, xmax, ymax],
                    "size": [ref_w, ref_h],
                })

        if has_target and has_unknown:
            mixed_label_xmls.append(xml_path.name)
        elif has_unknown and not has_target:
            non_target_only_xmls.append(xml_path.name)

    duplicate_groups = [names for names in hash_to_files.values() if len(names) > 1]

    return {
        "country_dir": str(country_dir),
        "train_images": len(train_images),
        "train_xmls": len(train_xmls),
        "test_images": len(test_images),
        "images_without_xml": len(images_without_xml),
        "images_without_xml_samples": images_without_xml[:10],
        "xmls_without_image": len(xmls_without_image),
        "xmls_without_image_samples": xmls_without_image[:10],
        "malformed_xmls": len(malformed_xmls),
        "malformed_xml_samples": malformed_xmls[:10],
        "corrupt_images": len(corrupt_images),
        "corrupt_image_samples": corrupt_images[:10],
        "dimension_mismatches": len(dimension_mismatches),
        "dimension_mismatch_samples": dimension_mismatches[:10],
        "invalid_boxes": len(invalid_boxes),
        "invalid_box_samples": invalid_boxes[:10],
        "empty_annotation_xmls": len(empty_annotation_xmls),
        "mixed_label_xmls": len(mixed_label_xmls),
        "non_target_only_xmls": len(non_target_only_xmls),
        "target_class_distribution": {cls: int(class_counts.get(cls, 0)) for cls in TARGET_CLASSES},
        "unknown_class_distribution": dict(unknown_class_counts),
        "unknown_class_examples": dict(unknown_class_examples),
        "duplicate_image_groups": len(duplicate_groups),
        "duplicate_image_extra_copies": sum(len(g) - 1 for g in duplicate_groups),
        "duplicate_group_samples": duplicate_groups[:10],
        "image_width_range": [min(widths), max(widths)] if widths else None,
        "image_height_range": [min(heights), max(heights)] if heights else None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--country-dir", type=Path, default=Path("dataset/raw_rdd2022/RDD2022/India"))
    print(json.dumps(audit_country_annotations(parser.parse_args().country_dir), indent=2))
