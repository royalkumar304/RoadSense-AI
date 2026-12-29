"""Unit tests for the read-only dataset availability checker."""
import tempfile
import unittest
from pathlib import Path

from scripts.check_dataset_availability import check_availability


class TestDatasetAvailabilityChecker(unittest.TestCase):
    def test_reports_missing_without_creating_any_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report = check_availability(root)
            self.assertFalse(report["raw_rdd2022"]["exists"])
            self.assertFalse(report["ready_for_conversion"])
            self.assertFalse(report["ready_for_training"])
            self.assertFalse((root / "dataset").exists())

    def test_detects_valid_raw_subset_and_prepared_dataset_read_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_japan = root / "dataset" / "raw_rdd2022" / "RDD2022" / "Japan" / "train"
            (raw_japan / "images").mkdir(parents=True)
            (raw_japan / "annotations" / "xmls").mkdir(parents=True)
            (raw_japan / "images" / "sample.jpg").write_bytes(b"jpg")
            (raw_japan / "annotations" / "xmls" / "sample.xml").write_text("<annotation/>", encoding="utf-8")

            grouped = root / "dataset" / "roadsense_yolo_grouped"
            grouped.mkdir(parents=True)
            (grouped / "data.yaml").write_text("nc: 4\n", encoding="utf-8")
            (grouped / "dataset_manifest.csv").write_text("Prepared Image\n", encoding="utf-8")
            for split in ("train", "val", "test"):
                (grouped / "images" / split).mkdir(parents=True)
                (grouped / "labels" / split).mkdir(parents=True)
                (grouped / "images" / split / "a.jpg").write_bytes(b"jpg")
                (grouped / "labels" / split / "a.txt").write_text("3 0.5 0.5 0.2 0.2\n", encoding="utf-8")

            report = check_availability(root)
            self.assertTrue(report["ready_for_conversion"])
            self.assertEqual(report["raw_rdd2022"]["countries_present"], 1)
            self.assertTrue(report["prepared_datasets"]["roadsense_yolo_grouped"]["ready_for_training"])
            self.assertFalse(report["prepared_datasets"]["roadsense_yolo"]["ready_for_training"])
            self.assertTrue(report["ready_for_training"])


if __name__ == "__main__":
    unittest.main()
