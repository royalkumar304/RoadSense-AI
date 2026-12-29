"""Unit and API integration tests for MVP video inference, frame sampling, and track deduplication."""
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
from ml.inference import CLASS_DESCRIPTIONS, RoadDamageDetector


def _create_synthetic_video(directory: Path, num_frames: int = 12, fps: float = 6.0) -> tuple[Path, str]:
    """Create a real readable synthetic video clip for OpenCV VideoCapture tests."""
    for ext, fourcc_str, mime in ((".mp4", "mp4v", "video/mp4"), (".avi", "MJPG", "video/x-msvideo")):
        target = directory / f"sample{ext}"
        writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*fourcc_str), fps, (160, 120))
        if writer.isOpened():
            for i in range(num_frames):
                frame = np.full((120, 160, 3), (i * 15) % 255, dtype=np.uint8)
                writer.write(frame)
            writer.release()
            if target.is_file() and target.stat().st_size > 0:
                cap = cv2.VideoCapture(str(target))
                ok, _ = cap.read()
                cap.release()
                if ok:
                    return target, mime
        else:
            writer.release()
    raise RuntimeError("No working OpenCV VideoWriter codec available in test environment.")


class TestVideoInferenceUnit(unittest.TestCase):
    def test_predict_video_samples_frames_associates_tracks_and_deduplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            video_path, _ = _create_synthetic_video(tmp_dir, num_frames=12, fps=6.0)

            detector = object.__new__(RoadDamageDetector)
            detector.model_version = "mock-4class-v1"
            detector.device = "cpu"
            detector.class_names = {0: "D00", 1: "D10", 2: "D20", 3: "D40"}

            def fake_predict_image(frame_bgr, conf_threshold=0.25, iou_threshold=0.45, imgsz=640):
                h, w = frame_bgr.shape[:2]
                payload = {
                    "model_version": "mock-4class-v1",
                    "device": "CPU",
                    "conf_threshold": conf_threshold,
                    "iou_threshold": iou_threshold,
                    "image_width": w,
                    "image_height": h,
                    "inference_time_ms": 5.0,
                    "total_detections": 1,
                    "class_counts": {"D00": 0, "D10": 0, "D20": 0, "D40": 1},
                    "detections": [
                        {
                            "class_id": 3,
                            "class_name": "D40",
                            "description": CLASS_DESCRIPTIONS["D40"],
                            "confidence": 0.85,
                            "bbox_xyxy": [20.0, 20.0, 80.0, 70.0],
                            "bbox_norm": [0.3125, 0.375, 0.375, 0.4167],
                            "area_ratio": 0.15625,
                        }
                    ],
                }
                return payload, frame_bgr.copy()

            with patch.object(detector, "predict_image", side_effect=fake_predict_image):
                # 12 frames @ 6 FPS = 2s; sample_fps=2.0 -> stride=3 -> 4 sampled frames, bounded by max_frames=3
                result, rep_bgr = detector.predict_video(
                    video_path,
                    sample_fps=2.0,
                    max_frames=3,
                    annotated_dir=tmp_dir / "frames",
                    frame_prefix="clip",
                )

            self.assertIsNotNone(rep_bgr)
            self.assertEqual(result["sampled_frames_count"], 3)
            self.assertEqual(result["raw_frame_detections"], 3)
            # Same bounding box across 3 adjacent sampled frames collapses into 1 unique candidate track
            self.assertEqual(result["total_unique_tracks"], 1)
            self.assertEqual(len(result["deduplicated_detections"]), 1)
            self.assertEqual(result["class_counts"], {"D00": 0, "D10": 0, "D20": 0, "D40": 1})
            self.assertEqual(result["tracks"][0]["observations"], 3)

    def test_predict_video_rejects_corrupt_video(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "corrupt.mp4"
            bad.write_bytes(b"not a real video stream")
            detector = object.__new__(RoadDamageDetector)
            with self.assertRaises(ValueError):
                detector.predict_video(bad)


class TestVideoDetectionApi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stack = ExitStack()
        tmp = Path(cls.stack.enter_context(tempfile.TemporaryDirectory()))
        cls.engine = create_engine(f"sqlite:///{tmp / 'video_test.db'}", connect_args={"check_same_thread": False})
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
        cls.video_tmp = tmp

    @classmethod
    def tearDownClass(cls):
        cls.client_ctx.__exit__(None, None, None)
        app.dependency_overrides.pop(get_db, None)
        cls.engine.dispose()
        cls.stack.close()

    def test_video_upload_validation_and_unavailable_model_503(self):
        bad_ext = self.client.post("/api/detect/video", files={"file": ("notes.txt", b"abc", "text/plain")})
        self.assertEqual(bad_ext.status_code, 400)

        empty_vid = self.client.post("/api/detect/video", files={"file": ("empty.mp4", b"", "video/mp4")})
        self.assertEqual(empty_vid.status_code, 400)

        corrupt_vid = self.client.post("/api/detect/video", files={"file": ("bad.mp4", b"badbytes", "video/mp4")})
        self.assertEqual(corrupt_vid.status_code, 400)

        with patch.object(backend_module, "MAX_VIDEO_UPLOAD_BYTES", 16):
            too_big = self.client.post("/api/detect/video", files={"file": ("big.mp4", b"0" * 64, "video/mp4")})
            self.assertEqual(too_big.status_code, 413)

        bad_bounds = self.client.post(
            "/api/detect/video",
            files={"file": ("clip.mp4", b"000", "video/mp4")},
            data={"max_frames": "100"},
        )
        self.assertEqual(bad_bounds.status_code, 400)

        video_path, mime = _create_synthetic_video(self.video_tmp, num_frames=6, fps=6.0)
        with patch.object(backend_module, "resolve_detector", return_value=None), \
             patch.object(backend_module, "detector_load_error", "No 4-class weights"):
            with video_path.open("rb") as f:
                res = self.client.post("/api/detect/video", files={"file": (video_path.name, f, mime)})
        self.assertEqual(res.status_code, 503)

    def test_mocked_video_detection_avoids_double_counting_and_persists_db(self):
        video_path, mime = _create_synthetic_video(self.video_tmp, num_frames=9, fps=3.0)

        fake_detector = MagicMock()
        fake_detector.predict_video.return_value = (
            {
                "model_version": "roadsense-mock-v1",
                "device": "CPU",
                "conf_threshold": 0.25,
                "iou_threshold": 0.45,
                "native_fps": 3.0,
                "sample_fps": 1.0,
                "max_frames": 30,
                "sampled_frames_count": 3,
                "image_width": 160,
                "image_height": 120,
                "inference_time_ms": 18.4,
                "raw_frame_detections": 3,
                "total_unique_tracks": 1,
                "class_counts": {"D00": 1, "D10": 0, "D20": 0, "D40": 0},
                "tracks": [
                    {
                        "candidate_track_id": 1,
                        "class_name": "D00",
                        "first_timestamp_sec": 0.0,
                        "last_timestamp_sec": 2.0,
                        "observations": 3,
                    }
                ],
                "deduplicated_detections": [
                    {
                        "class_id": 0,
                        "class_name": "D00",
                        "description": "Longitudinal crack",
                        "confidence": 0.91,
                        "bbox_xyxy": [10.0, 10.0, 50.0, 40.0],
                        "bbox_norm": [0.1875, 0.2083, 0.25, 0.25],
                        "area_ratio": 0.0625,
                    }
                ],
                "frames": [
                    {
                        "frame_index": i * 3,
                        "timestamp_sec": float(i),
                        "inference_time_ms": 6.0,
                        "total_detections": 1,
                        "class_counts": {"D00": 1, "D10": 0, "D20": 0, "D40": 0},
                        "detections": [
                            {
                                "class_id": 0,
                                "class_name": "D00",
                                "description": "Longitudinal crack",
                                "confidence": 0.91,
                                "bbox_xyxy": [10.0, 10.0, 50.0, 40.0],
                                "bbox_norm": [0.1875, 0.2083, 0.25, 0.25],
                                "area_ratio": 0.0625,
                            }
                        ],
                    }
                    for i in range(3)
                ],
            },
            np.full((120, 160, 3), 180, dtype=np.uint8),
        )

        with patch.object(backend_module, "resolve_detector", return_value=fake_detector):
            with video_path.open("rb") as f:
                res = self.client.post(
                    "/api/detect/video",
                    files={"file": (video_path.name, f, mime)},
                    data={"sample_fps": "1.0", "max_frames": "30", "road_importance": "local", "location_name": "Ring Road"},
                )

        self.assertEqual(res.status_code, 200, res.text)
        body = res.json()
        self.assertIsNotNone(body["inspection_id"])
        self.assertEqual(body["total_unique_tracks"], 1)
        self.assertEqual(body["raw_frame_detections"], 3)
        self.assertEqual(len(body["detections"]), 1)
        # 1 D00 (1.0) + area_factor(min(5, 0.0625*25=1.5625)) = 2.56 -> Medium (not inflated by 3 frames!)
        self.assertEqual(body["prioritisation"]["priority_label"], "Medium")
        self.assertEqual(body["prioritisation"]["factors"]["defect_count"], 1)

        # Verify persisted inspection & representative annotated frame serving
        saved = self.client.get(f"/api/inspections/{body['inspection_id']}")
        self.assertEqual(saved.status_code, 200)
        self.assertEqual(saved.json()["total_detections"], 1)
        self.assertEqual(self.client.get(body["representative_frame_url"]).status_code, 200)

        self.assertEqual(self.client.delete(f"/api/inspections/{body['inspection_id']}").status_code, 204)


if __name__ == "__main__":
    unittest.main()
