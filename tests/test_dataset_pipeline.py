"""Tests for the RDD2022 dataset conversion, grouped splitting, validation, and CPU/CUDA training config."""
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from ml import train
from scripts.build_yolo_dataset import build_dataset
from scripts.prepare_splits import prepare_splits
from scripts.validate_dataset import validate_dataset


class TestDatasetPipelineAndTraining(unittest.TestCase):
    def test_convert_split_and_validate_prevents_leakage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            img_dir = raw / "Japan" / "train" / "images"
            xml_dir = raw / "Japan" / "train" / "annotations" / "xmls"
            img_dir.mkdir(parents=True)
            xml_dir.mkdir(parents=True)

            box = "<bndbox><xmin>4</xmin><ymin>6</ymin><xmax>24</xmax><ymax>26</ymax></bndbox>"
            classes = ["D00", "D10", "D20", "D40"]
            for idx in range(6):
                name = f"Japan_00{idx // 2}_{idx}.jpg"
                Image.new("RGB", (40, 40), (idx * 35, 50, 90)).save(img_dir / name)
                cls_name = classes[idx % 4]
                (xml_dir / f"{Path(name).stem}.xml").write_text(
                    f"<annotation><size><width>40</width><height>40</height></size>"
                    f"<object><name>{cls_name}</name>{box}</object></annotation>",
                    encoding="utf-8",
                )

            # Add an exact duplicate image under another filename to verify deduplication
            (img_dir / "Japan_dup_99.jpg").write_bytes((img_dir / "Japan_000_0.jpg").read_bytes())
            (xml_dir / "Japan_dup_99.xml").write_text(
                f"<annotation><size><width>40</width><height>40</height></size>"
                f"<object><name>D40</name>{box}</object></annotation>",
                encoding="utf-8",
            )

            converted = root / "converted"
            build_dataset(raw, converted, audit_only=False)
            self.assertTrue((converted / "data.yaml").is_file())
            with (converted / "dataset_manifest.csv").open("r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 7)
            self.assertTrue(all(r["Source SHA256"] and r["Source XML"] for r in rows))

            grouped = root / "grouped"
            summary = prepare_splits(converted, grouped, mode="grouped", val_ratio=0.2, test_ratio=0.2, seed=42)
            self.assertEqual(summary["duplicates_removed"], 1)
            report = validate_dataset(grouped)
            self.assertEqual(sum(report["splits"].values()), 6)
            self.assertEqual(report["leakage_checks"], {"train_val": 0, "train_test": 0, "val_test": 0})

    def test_grouped_split_rejects_flat_single_group_filenames(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            img_dir = raw / "India" / "train" / "images"
            xml_dir = raw / "India" / "train" / "annotations" / "xmls"
            img_dir.mkdir(parents=True)
            xml_dir.mkdir(parents=True)
            box = "<bndbox><xmin>4</xmin><ymin>6</ymin><xmax>24</xmax><ymax>26</ymax></bndbox>"
            for idx in range(4):
                Image.new("RGB", (40, 40), (idx * 40, 20, 20)).save(img_dir / f"India_00000{idx}.jpg")
                (xml_dir / f"India_00000{idx}.xml").write_text(
                    f"<annotation><size><width>40</width><height>40</height></size>"
                    f"<object><name>D40</name>{box}</object></annotation>",
                    encoding="utf-8",
                )
            converted = root / "converted"
            build_dataset(raw, converted, audit_only=False)
            with self.assertRaisesRegex(ValueError, "Cannot reliably infer scene groups"):
                prepare_splits(converted, root / "grouped", mode="grouped", seed=42)

    def test_train_config_supports_cpu_fallback_and_reproducible_seed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config").mkdir()
            (root / "data.yaml").write_text("train: images/train\nval: images/val\nnc: 4\nnames: {0: D00, 1: D10, 2: D20, 3: D40}\n")
            (root / "base.pt").touch()
            cfg = {
                "common": {
                    "model": "base.pt",
                    "epochs": 2,
                    "imgsz": 640,
                    "batch": 8,
                    "workers": 4,
                    "device": "0",
                    "amp": True,
                    "seed": 42,
                    "deterministic": True,
                },
                "experiments": {"grouped_split": {"data": "data.yaml", "description": "test"}},
            }
            (root / "config" / "experiments.json").write_text(json.dumps(cfg), encoding="utf-8")

            with patch.object(train, "PROJECT_ROOT", root), \
                 patch.object(train, "YOLO") as mock_yolo, \
                 patch.object(train.torch.cuda, "is_available", return_value=False), \
                 patch.object(sys, "argv", ["train", "--experiment", "grouped_split"]):
                train.main()
                kwargs = mock_yolo.return_value.train.call_args.kwargs
                self.assertEqual(kwargs["device"], "cpu")
                self.assertFalse(kwargs["amp"])
                self.assertEqual(kwargs["seed"], 42)
                self.assertTrue(kwargs["deterministic"])


if __name__ == "__main__":
    unittest.main()
