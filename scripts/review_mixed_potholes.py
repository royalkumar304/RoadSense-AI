"""Export mixed pothole + non-target label images from raw country archives for review."""
import csv
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from pathlib import Path

TARGET_CLASSES = {"D00", "D10", "D20", "D40"}


def build(source_dir: Path, output_dir: Path) -> dict:
    source_dir = Path(source_dir)
    output_dir = Path(output_dir)
    previews_dir = output_dir / "previews"
    previews_dir.mkdir(parents=True, exist_ok=True)

    counts: Counter[str] = Counter()
    rows: list[dict] = []

    for zip_path in sorted(source_dir.glob("*.zip")):
        country = zip_path.stem
        with zipfile.ZipFile(zip_path, "r") as archive:
            names = set(archive.namelist())
            for entry in sorted(names):
                if not entry.endswith(".xml") or "/annotations/xmls/" not in entry:
                    continue
                root = ET.fromstring(archive.read(entry))
                labels = [obj.findtext("name", "").strip() for obj in root.findall("object")]
                has_pothole = "D40" in labels
                has_non_target = any(lbl and lbl not in TARGET_CLASSES for lbl in labels)
                if not (has_pothole and has_non_target):
                    continue

                stem = Path(entry).stem
                prefix = entry.split("/annotations/xmls/")[0]
                img_entry = next(
                    (f"{prefix}/images/{stem}{ext}" for ext in (".jpg", ".jpeg", ".png") if f"{prefix}/images/{stem}{ext}" in names),
                    None,
                )
                if not img_entry:
                    continue
                preview_rel = Path("previews") / f"{country}_{stem}{Path(img_entry).suffix}"
                (output_dir / preview_rel).write_bytes(archive.read(img_entry))
                counts[country] += 1
                rows.append({
                    "country": country,
                    "image": img_entry,
                    "labels": ",".join(labels),
                    "preview": preview_rel.as_posix(),
                    "decision": "",
                })

    with (output_dir / "review.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("country", "image", "labels", "preview", "decision"))
        writer.writeheader()
        writer.writerows(rows)

    return {"potholes_by_country": dict(counts)}
