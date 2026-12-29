"""Safely extract a single country zip from the outer RDD2022 archive without path traversal."""
import argparse
import io
import json
import zipfile
from pathlib import Path

from PIL import Image


def extract_country_from_archive(
    outer_zip: Path,
    country: str,
    dest_root: Path,
    verify_images: bool = True,
) -> dict:
    outer_zip = Path(outer_zip).resolve()
    dest_root = Path(dest_root).resolve()
    if not outer_zip.is_file():
        raise FileNotFoundError(f"Outer archive not found: {outer_zip}")

    target_dir = dest_root / country
    if target_dir.exists() and any(target_dir.rglob("*")):
        raise FileExistsError(f"Destination already contains files (refusing overwrite): {target_dir}")

    entry_name = f"RDD2022/{country}.zip"
    with zipfile.ZipFile(outer_zip, "r") as outer:
        if entry_name not in outer.namelist():
            raise KeyError(f"Nested country archive not found: {entry_name}")
        raw_bytes = outer.read(entry_name)

    dest_root.mkdir(parents=True, exist_ok=True)
    extracted_files = 0
    corrupt_images: list[str] = []

    with zipfile.ZipFile(io.BytesIO(raw_bytes), "r") as inner:
        bad_member = inner.testzip()
        if bad_member is not None:
            raise zipfile.BadZipFile(f"CRC check failed for {bad_member} in {entry_name}")

        for member in inner.infolist():
            member_path = Path(member.filename)
            if member_path.is_absolute() or ".." in member_path.parts:
                raise ValueError(f"Unsafe zip entry path blocked: {member.filename}")
            dest_path = (dest_root / member_path).resolve()
            if not dest_path.is_relative_to(dest_root):
                raise ValueError(f"Zip path traversal blocked: {member.filename}")

            if member.is_dir():
                dest_path.mkdir(parents=True, exist_ok=True)
                continue

            dest_path.parent.mkdir(parents=True, exist_ok=True)
            data = inner.read(member.filename)
            dest_path.write_bytes(data)
            extracted_files += 1

            if verify_images and dest_path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                try:
                    with Image.open(dest_path) as img:
                        img.verify()
                except Exception:
                    corrupt_images.append(str(dest_path))

    jpgs = list(target_dir.rglob("*.jpg"))
    xmls = list(target_dir.rglob("*.xml"))
    train_jpgs = list((target_dir / "train" / "images").glob("*.jpg")) if (target_dir / "train" / "images").is_dir() else []
    train_xmls = list((target_dir / "train" / "annotations" / "xmls").glob("*.xml")) if (target_dir / "train" / "annotations" / "xmls").is_dir() else []
    test_jpgs = list((target_dir / "test" / "images").glob("*.jpg")) if (target_dir / "test" / "images").is_dir() else []

    return {
        "country": country,
        "destination": str(target_dir),
        "extracted_files": extracted_files,
        "total_jpgs": len(jpgs),
        "total_xmls": len(xmls),
        "train_images": len(train_jpgs),
        "train_xmls": len(train_xmls),
        "test_images": len(test_jpgs),
        "corrupt_images": corrupt_images,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--country", default="India")
    parser.add_argument("--dest", type=Path, default=Path("dataset/raw_rdd2022/RDD2022"))
    parser.add_argument("--no-verify-images", action="store_true")
    report = extract_country_from_archive(
        parser.parse_args().archive,
        parser.parse_args().country,
        parser.parse_args().dest,
        verify_images=not parser.parse_args().no_verify_images,
    )
    print(json.dumps(report, indent=2))
