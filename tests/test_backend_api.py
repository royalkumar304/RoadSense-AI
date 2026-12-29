"""Additional backend API, security, compatibility, and persistence tests for RoadSense AI."""
import os
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

os.environ.setdefault("ROADSENSE_DEVICE", "cpu")

import backend.app as backend_module
import backend.workflow as workflow_module
from backend.app import app
from backend.database import Base, get_db

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class TestBackendApiContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stack = ExitStack()
        tmp = Path(cls.stack.enter_context(tempfile.TemporaryDirectory()))
        cls.engine = create_engine(f"sqlite:///{tmp / 'api_test.db'}", connect_args={"check_same_thread": False})
        Base.metadata.create_all(cls.engine)
        cls.stack.enter_context(patch.object(backend_module, "engine", cls.engine))
        sessions = sessionmaker(bind=cls.engine)

        def override_db():
            with sessions() as db:
                yield db

        app.dependency_overrides[get_db] = override_db
        folders = {}
        for name, attr in (("originals", "ORIGINALS_DIR"), ("annotated", "ANNOTATED_DIR"), ("frames", "FRAMES_DIR")):
            d = tmp / name
            d.mkdir()
            folders[name] = d
            cls.stack.enter_context(patch.object(backend_module, attr, d))
        cls.stack.enter_context(patch.object(backend_module, "ALLOWED_STORAGE_FOLDERS", folders))
        cls.stack.enter_context(patch.object(workflow_module, "ORIGINALS", folders["originals"]))
        cls.client_ctx = TestClient(app)
        cls.client = cls.client_ctx.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.client_ctx.__exit__(None, None, None)
        app.dependency_overrides.pop(get_db, None)
        cls.engine.dispose()
        cls.stack.close()

    def test_health_and_model_status_unavailable_for_coco_baseline(self):
        health = self.client.get("/api/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json()["status"], "ok")
        self.assertTrue(health.json()["database_connected"])

        coco_weights = PROJECT_ROOT / "models" / "yolov8n.pt"
        if coco_weights.is_file():
            with patch.dict(os.environ, {"ROADSENSE_WEIGHTS": str(coco_weights)}), \
                 patch.object(backend_module, "detector_instance", None), \
                 patch.object(backend_module, "detector_load_error", None):
                status = self.client.get("/api/model/status")
                self.assertEqual(status.status_code, 200)
                data = status.json()
                self.assertFalse(data["model_loaded"])
                self.assertFalse(data["model_available"])
                self.assertIn("D00", data["classes"])
                self.assertIsNotNone(data["error"])

    def test_upload_validation_and_unavailable_model_error(self):
        # Unsupported MIME / extension
        bad_ext = self.client.post("/api/detect", files={"file": ("notes.txt", b"hello", "text/plain")})
        self.assertEqual(bad_ext.status_code, 400)

        # Corrupted PNG bytes
        corrupt_img = self.client.post("/api/detect", files={"file": ("broken.png", b"not-a-png", "image/png")})
        self.assertEqual(corrupt_img.status_code, 400)

        # Oversized payload
        with patch.object(backend_module, "MAX_UPLOAD_BYTES", 10):
            too_big = self.client.post("/api/detect", files={"file": ("big.png", b"0" * 32, "image/png")})
            self.assertEqual(too_big.status_code, 413)

        # Valid image when model checkpoint is missing -> 503 (never fabricated detections)
        ok, buf = cv2.imencode(".png", np.zeros((64, 64, 3), dtype=np.uint8))
        self.assertTrue(ok)
        with patch.object(backend_module, "resolve_detector", return_value=None), \
             patch.object(backend_module, "detector_load_error", "No RoadSense weights available"):
            res = self.client.post("/api/detect", files={"file": ("road.png", buf.tobytes(), "image/png")})
            self.assertEqual(res.status_code, 503)

    def test_detection_persistence_and_file_security(self):
        ok, buf = cv2.imencode(".jpg", np.full((120, 160, 3), 128, dtype=np.uint8))
        self.assertTrue(ok)
        fake_detector = MagicMock()
        fake_detector.active_device_name = "CPU"
        fake_detector.predict_image.return_value = (
            {
                "model_version": "roadsense-test-v1",
                "device": "CPU",
                "conf_threshold": 0.25,
                "iou_threshold": 0.45,
                "image_width": 160,
                "image_height": 120,
                "inference_time_ms": 12.5,
                "total_detections": 1,
                "class_counts": {"D00": 0, "D10": 0, "D20": 0, "D40": 1},
                "detections": [
                    {
                        "class_id": 3,
                        "class_name": "D40",
                        "description": "Pothole",
                        "confidence": 0.88,
                        "bbox_xyxy": [20.0, 30.0, 90.0, 80.0],
                        "bbox_norm": [0.34375, 0.458333, 0.4375, 0.416667],
                        "area_ratio": 0.182292,
                    }
                ],
            },
            np.full((120, 160, 3), 200, dtype=np.uint8),
        )

        with patch.object(backend_module, "resolve_detector", return_value=fake_detector):
            res = self.client.post(
                "/api/detect",
                files={"file": ("street.jpg", buf.tobytes(), "image/jpeg")},
                data={"conf_threshold": "0.25", "iou_threshold": "0.45", "road_importance": "highway", "location_name": "Main St"},
            )
        self.assertEqual(res.status_code, 200, res.text)
        body = res.json()
        self.assertIsNotNone(body["inspection_id"])
        self.assertEqual(body["total_detections"], 1)
        self.assertEqual(body["prioritisation"]["priority_label"], "Urgent review")

        # Verify persisted in /api/detections & /api/analytics/summary
        listed = self.client.get("/api/detections").json()
        self.assertTrue(any(row["id"] == body["inspection_id"] for row in listed))
        summary = self.client.get("/api/analytics/summary").json()
        self.assertGreaterEqual(summary["total_detections"], 1)

        # Verify annotated file accessible and path traversal blocked
        self.assertEqual(self.client.get(body["annotated_image_url"]).status_code, 200)
        self.assertIn(self.client.get("/api/files/originals/..%2Fapp.py").status_code, (400, 404))

        # Cleanup
        del_res = self.client.delete(f"/api/inspections/{body['inspection_id']}")
        self.assertEqual(del_res.status_code, 204)


if __name__ == "__main__":
    unittest.main()
