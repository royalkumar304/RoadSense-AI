"""RoadSense AI FastAPI backend application."""
import json
import os
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import torch
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from sqlalchemy import text
from sqlalchemy.orm import Session, sessionmaker

import backend.workflow as workflow_module
from backend.database import Base, PROJECT_ROOT, engine, get_db
from backend.models import DetectionResult, Inspection, utc_now
from backend.schemas import (
    DetectResponse,
    HealthResponse,
    InspectionCreate,
    InspectionPatch,
    ModelStatusResponse,
    VideoDetectResponse,
)
from ml.inference import CLASS_DESCRIPTIONS, RoadDamageDetector
from ml.prioritisation import compute_maintenance_priority

load_dotenv(PROJECT_ROOT / ".env", override=False)

DATA_DIR = (PROJECT_ROOT / "data").resolve()
ORIGINALS_DIR = (DATA_DIR / "originals").resolve()
ANNOTATED_DIR = (DATA_DIR / "annotated").resolve()
FRAMES_DIR = (DATA_DIR / "frames").resolve()
ALLOWED_STORAGE_FOLDERS = {
    "originals": ORIGINALS_DIR,
    "annotated": ANNOTATED_DIR,
    "frames": FRAMES_DIR,
}

for _folder in ALLOWED_STORAGE_FOLDERS.values():
    _folder.mkdir(parents=True, exist_ok=True)

workflow_module.ORIGINALS = ORIGINALS_DIR

ALLOWED_IMAGE_MIME_TYPES = {"image/jpeg", "image/jpg", "image/png"}
ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
MAX_UPLOAD_BYTES = int(os.getenv("ROADSENSE_MAX_UPLOAD_MB", "15")) * 1024 * 1024

ALLOWED_VIDEO_MIME_TYPES = {
    "video/mp4",
    "video/x-msvideo",
    "video/avi",
    "video/quicktime",
    "video/x-matroska",
    "application/octet-stream",
}
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}
MAX_VIDEO_UPLOAD_BYTES = int(os.getenv("ROADSENSE_MAX_VIDEO_MB", "50")) * 1024 * 1024

detector_instance: Optional[RoadDamageDetector] = None
detector_load_error: Optional[str] = None


def resolve_detector() -> Optional[RoadDamageDetector]:
    """Load and cache a verified 4-class RoadSense checkpoint without silent COCO fallback."""
    global detector_instance, detector_load_error
    if detector_instance is not None:
        return detector_instance

    explicit_weights = os.getenv("ROADSENSE_WEIGHTS", "").strip()
    device = os.getenv("ROADSENSE_DEVICE", "auto").strip() or "auto"

    if explicit_weights:
        candidate = Path(explicit_weights)
        if not candidate.is_absolute():
            candidate = (PROJECT_ROOT / candidate).resolve()
        if not candidate.is_file():
            detector_load_error = (
                f"Configured ROADSENSE_WEIGHTS checkpoint was not found ({candidate.name})."
            )
            return None
        model_version = os.getenv("ROADSENSE_MODEL_VERSION", "").strip() or candidate.parent.parent.name
        try:
            detector_instance = RoadDamageDetector(
                weights_path=candidate,
                device=device,
                model_version=model_version,
            )
            detector_load_error = None
            return detector_instance
        except Exception as exc:
            detector_load_error = f"Incompatible checkpoint in ROADSENSE_WEIGHTS: {exc}"
            return None

    default_candidates = [
        PROJECT_ROOT / "runs" / "grouped_split" / "weights" / "best.pt",
        PROJECT_ROOT / "runs" / "random_split" / "weights" / "best.pt",
        PROJECT_ROOT / "models" / "roadsense_best.pt",
        PROJECT_ROOT / "models" / "best.pt",
    ]
    for candidate in default_candidates:
        if candidate.is_file():
            model_version = os.getenv("ROADSENSE_MODEL_VERSION", "").strip() or candidate.parent.parent.name
            try:
                detector_instance = RoadDamageDetector(
                    weights_path=candidate,
                    device=device,
                    model_version=model_version,
                )
                detector_load_error = None
                return detector_instance
            except Exception as exc:
                detector_load_error = f"Checkpoint {candidate.name} failed RoadSense class check: {exc}"
                return None

    coco_baseline = PROJECT_ROOT / "models" / "yolov8n.pt"
    if coco_baseline.is_file():
        detector_load_error = (
            "No RoadSense-trained 4-class checkpoint (D00, D10, D20, D40) is present. "
            "models/yolov8n.pt is an 80-class COCO pretrained model and is not compatible with road-damage inference."
        )
    else:
        detector_load_error = (
            "No RoadSense-trained 4-class checkpoint (D00, D10, D20, D40) found. "
            "Place a trained best.pt in runs/grouped_split/weights/best.pt or set ROADSENSE_WEIGHTS."
        )
    return None


def get_experiments() -> dict[str, Any]:
    """Return experiment run status without attributing published metrics to partial local runs."""
    published_file = PROJECT_ROOT / "config" / "published_test_metrics.json"
    published: dict[str, Any] = {}
    if published_file.is_file():
        published = json.loads(published_file.read_text(encoding="utf-8"))

    runs: dict[str, Any] = {}
    runs_dir = PROJECT_ROOT / "runs"
    if runs_dir.is_dir():
        for entry in sorted(runs_dir.iterdir()):
            if entry.is_dir():
                metrics_file = entry / "test_metrics.json"
                run_info: dict[str, Any] = {"source": "local_run"}
                if metrics_file.is_file():
                    run_info["test_metrics"] = json.loads(metrics_file.read_text(encoding="utf-8"))
                runs[entry.name] = run_info

    for name, metrics in published.items():
        if name not in runs:
            runs[name] = {"source": "published", "test_metrics": metrics}
    return {"runs": runs}


@asynccontextmanager
async def lifespan(_: FastAPI):
    Base.metadata.create_all(bind=engine)
    session_factory = sessionmaker(autocommit=False, autoflush=False, bind=engine, future=True)
    with session_factory() as db:
        workflow_module.restore_confirmed_priorities(db)
        db.commit()
    resolve_detector()
    yield


app = FastAPI(
    title="RoadSense AI API",
    description="AI-Powered Road Damage Detection & Maintenance Prioritisation API",
    version="1.0.0",
    lifespan=lifespan,
)

cors_origins = [
    origin.strip()
    for origin in os.getenv("ROADSENSE_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(workflow_module.router)


def _serialize_inspection(insp: Inspection) -> dict[str, Any]:
    effective_priority = (
        insp.confirmed_priority.priority_label
        if insp.confirmed_priority is not None
        else insp.priority_label
    )
    review_rev = insp.confirmed_priority.revision if insp.confirmed_priority is not None else 0
    class_counts = {name: 0 for name in CLASS_DESCRIPTIONS}
    dets = []
    for d in insp.detections:
        class_counts[d.class_name] = class_counts.get(d.class_name, 0) + 1
        dets.append({
            "id": d.id,
            "class_id": d.class_id,
            "class_name": d.class_name,
            "description": d.description,
            "confidence": d.confidence,
            "bbox_xyxy": [d.x1, d.y1, d.x2, d.y2],
            "area_ratio": d.area_ratio,
        })
    return {
        "id": insp.id,
        "original_filename": insp.original_filename,
        "annotated_filename": insp.annotated_filename,
        "original_image_url": f"/api/files/originals/{insp.original_filename}",
        "annotated_image_url": f"/api/files/annotated/{insp.annotated_filename}",
        "model_version": insp.model_version,
        "conf_threshold": insp.conf_threshold,
        "iou_threshold": insp.iou_threshold,
        "inference_time_ms": insp.inference_time_ms,
        "image_width": insp.image_width,
        "image_height": insp.image_height,
        "total_detections": insp.total_detections,
        "location_source": insp.location_source,
        "location_name": insp.location_name,
        "latitude": insp.latitude,
        "longitude": insp.longitude,
        "road_importance": insp.road_importance,
        "priority_label": effective_priority,
        "model_priority_label": insp.priority_label,
        "priority_score": insp.priority_score,
        "priority_review_revision": review_rev,
        "status": insp.status,
        "notes": insp.notes,
        "created_at": insp.created_at.isoformat() if insp.created_at else None,
        "updated_at": insp.updated_at.isoformat() if insp.updated_at else None,
        "class_counts": class_counts,
        "detections": dets,
    }


def _model_status_payload() -> ModelStatusResponse:
    detector = resolve_detector()
    weights_configured = bool(os.getenv("ROADSENSE_WEIGHTS", "").strip())
    if detector is not None:
        return ModelStatusResponse(
            model_loaded=True,
            model_available=True,
            model_version=detector.model_version,
            architecture=detector.architecture,
            classes=CLASS_DESCRIPTIONS,
            device=detector.active_device_name,
            checkpoint_bytes=detector.checkpoint_bytes,
            parameter_count=detector.parameter_count,
            weights_configured=weights_configured or True,
            message=f"RoadSense model loaded ({detector.architecture}) on {detector.active_device_name}.",
            error=None,
        )
    return ModelStatusResponse(
        model_loaded=False,
        model_available=False,
        model_version=None,
        architecture="YOLOv8 (awaiting RoadSense 4-class checkpoint)",
        classes=CLASS_DESCRIPTIONS,
        device="CUDA" if torch.cuda.is_available() else "CPU",
        checkpoint_bytes=None,
        parameter_count=None,
        weights_configured=weights_configured,
        message=detector_load_error or "RoadSense model checkpoint is not loaded.",
        error=detector_load_error,
    )


@app.get("/api/health", response_model=HealthResponse)
def health(db: Session = Depends(get_db)) -> HealthResponse:
    db_ok = False
    try:
        db.execute(text("SELECT 1"))
        db_ok = True
    except Exception:
        db_ok = False
    detector = resolve_detector()
    device = detector.active_device_name if detector else ("CUDA" if torch.cuda.is_available() else "CPU")
    return HealthResponse(
        status="ok" if db_ok else "degraded",
        database_connected=db_ok,
        model_loaded=detector is not None,
        device=device,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )


@app.get("/api/model/status", response_model=ModelStatusResponse)
def model_status() -> ModelStatusResponse:
    return _model_status_payload()


@app.get("/api/model/info", response_model=ModelStatusResponse)
def model_info() -> ModelStatusResponse:
    return _model_status_payload()


@app.get("/api/experiments")
def experiments_endpoint() -> dict[str, Any]:
    return get_experiments()


@app.post("/api/detect", response_model=DetectResponse)
async def detect_road_damage(
    file: UploadFile = File(...),
    conf_threshold: float = Form(0.25),
    iou_threshold: float = Form(0.45),
    road_importance: str = Form("local"),
    location_name: Optional[str] = Form(None),
    save_inspection: bool = Form(True),
    db: Session = Depends(get_db),
) -> DetectResponse:
    if not (0.01 <= conf_threshold <= 0.99) or not (0.05 <= iou_threshold <= 0.95):
        raise HTTPException(status_code=400, detail="Confidence and IoU thresholds must be within valid bounds.")

    content_type = (file.content_type or "").lower()
    ext = Path(file.filename or "").suffix.lower()
    if content_type not in ALLOWED_IMAGE_MIME_TYPES or ext not in ALLOWED_IMAGE_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Only JPG, JPEG, and PNG images are supported.")

    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty.")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Uploaded file exceeds maximum allowed size ({MAX_UPLOAD_BYTES // (1024 * 1024)} MB).",
        )

    arr = np.frombuffer(raw, dtype=np.uint8)
    image_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image_bgr is None or image_bgr.size == 0:
        raise HTTPException(status_code=400, detail="Invalid or corrupted image content.")

    detector = resolve_detector()
    if detector is None:
        raise HTTPException(
            status_code=503,
            detail=detector_load_error or "Compatible RoadSense 4-class model weights are unavailable.",
        )

    payload, annotated_bgr = detector.predict_image(
        image_bgr,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
    )
    prio = compute_maintenance_priority(
        payload["detections"],
        road_importance=road_importance,
    ).to_dict()

    file_stem = uuid.uuid4().hex
    orig_name = f"{file_stem}{ext}"
    ann_name = f"{file_stem}_annotated.jpg"
    ORIGINALS_DIR.mkdir(parents=True, exist_ok=True)
    ANNOTATED_DIR.mkdir(parents=True, exist_ok=True)
    (ORIGINALS_DIR / orig_name).write_bytes(raw)
    if not cv2.imwrite(str(ANNOTATED_DIR / ann_name), annotated_bgr):
        raise HTTPException(status_code=500, detail="Failed to save annotated image.")

    inspection_id: Optional[int] = None
    created_at: Optional[datetime] = None
    if save_inspection:
        insp = Inspection(
            original_filename=orig_name,
            annotated_filename=ann_name,
            model_version=payload["model_version"],
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
            inference_time_ms=payload["inference_time_ms"],
            image_width=payload["image_width"],
            image_height=payload["image_height"],
            total_detections=payload["total_detections"],
            location_source="user_provided" if location_name else None,
            location_name=location_name.strip() if location_name else None,
            road_importance=road_importance,
            priority_label=prio["priority_label"],
            priority_score=prio["decision_support_score"],
            status="pending",
        )
        db.add(insp)
        db.flush()
        for det in payload["detections"]:
            x1, y1, x2, y2 = det["bbox_xyxy"]
            db.add(DetectionResult(
                inspection_id=insp.id,
                class_id=det["class_id"],
                class_name=det["class_name"],
                description=det["description"],
                confidence=det["confidence"],
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
                area_ratio=det["area_ratio"],
            ))
        db.commit()
        db.refresh(insp)
        inspection_id = insp.id
        created_at = insp.created_at

    return DetectResponse(
        inspection_id=inspection_id,
        original_filename=orig_name,
        annotated_filename=ann_name,
        original_image_url=f"/api/files/originals/{orig_name}",
        annotated_image_url=f"/api/files/annotated/{ann_name}",
        model_version=payload["model_version"],
        device=payload["device"],
        conf_threshold=payload["conf_threshold"],
        iou_threshold=payload["iou_threshold"],
        image_width=payload["image_width"],
        image_height=payload["image_height"],
        inference_time_ms=payload["inference_time_ms"],
        total_detections=payload["total_detections"],
        class_counts=payload["class_counts"],
        detections=payload["detections"],
        prioritisation=prio,
        created_at=created_at,
    )


def _validate_video_file(video_path: Path) -> None:
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            raise HTTPException(status_code=400, detail="Invalid or corrupted video file.")
        ok, frame = cap.read()
        if not ok or frame is None or frame.size == 0:
            raise HTTPException(status_code=400, detail="Video contains no decodable frames.")
    finally:
        cap.release()


@app.post("/api/detect/video", response_model=VideoDetectResponse)
async def detect_road_damage_video(
    file: UploadFile = File(...),
    sample_fps: float = Form(1.0),
    max_frames: int = Form(30),
    conf_threshold: float = Form(0.25),
    iou_threshold: float = Form(0.45),
    road_importance: str = Form("local"),
    location_name: Optional[str] = Form(None),
    save_inspection: bool = Form(True),
    db: Session = Depends(get_db),
) -> VideoDetectResponse:
    if not (0.1 <= sample_fps <= 10.0) or not (1 <= max_frames <= 30):
        raise HTTPException(status_code=400, detail="sample_fps must be in [0.1, 10.0] and max_frames in [1, 30].")
    if not (0.01 <= conf_threshold <= 0.99) or not (0.05 <= iou_threshold <= 0.95):
        raise HTTPException(status_code=400, detail="Confidence and IoU thresholds must be within valid bounds.")

    content_type = (file.content_type or "").lower()
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTENSIONS or (content_type and content_type not in ALLOWED_VIDEO_MIME_TYPES):
        raise HTTPException(status_code=400, detail="Only MP4, AVI, MOV, and MKV video files are supported.")

    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded video file is empty.")
    if len(raw) > MAX_VIDEO_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Uploaded video exceeds maximum allowed size ({MAX_VIDEO_UPLOAD_BYTES // (1024 * 1024)} MB).",
        )

    file_stem = uuid.uuid4().hex
    orig_name = f"{file_stem}{ext}"
    ORIGINALS_DIR.mkdir(parents=True, exist_ok=True)
    video_path = ORIGINALS_DIR / orig_name
    video_path.write_bytes(raw)

    try:
        _validate_video_file(video_path)
        detector = resolve_detector()
        if detector is None:
            raise HTTPException(
                status_code=503,
                detail=detector_load_error or "Compatible RoadSense 4-class model weights are unavailable.",
            )

        video_payload, representative_bgr = detector.predict_video(
            video_path,
            sample_fps=sample_fps,
            max_frames=max_frames,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
            annotated_dir=FRAMES_DIR,
            frame_prefix=file_stem,
        )
    except HTTPException:
        video_path.unlink(missing_ok=True)
        raise
    except ValueError as exc:
        video_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception:
        video_path.unlink(missing_ok=True)
        raise

    dedup_detections = video_payload["deduplicated_detections"]
    prio = compute_maintenance_priority(
        dedup_detections,
        road_importance=road_importance,
    ).to_dict()

    ann_name = f"{file_stem}_representative.jpg"
    ANNOTATED_DIR.mkdir(parents=True, exist_ok=True)
    if representative_bgr is None or not cv2.imwrite(str(ANNOTATED_DIR / ann_name), representative_bgr):
        raise HTTPException(status_code=500, detail="Failed to save representative annotated video frame.")

    inspection_id: Optional[int] = None
    created_at: Optional[datetime] = None
    if save_inspection:
        insp = Inspection(
            original_filename=orig_name,
            annotated_filename=ann_name,
            model_version=video_payload["model_version"],
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
            inference_time_ms=video_payload["inference_time_ms"],
            image_width=video_payload["image_width"],
            image_height=video_payload["image_height"],
            total_detections=len(dedup_detections),
            location_source="user_provided" if location_name else None,
            location_name=location_name.strip() if location_name else None,
            road_importance=road_importance,
            priority_label=prio["priority_label"],
            priority_score=prio["decision_support_score"],
            status="pending",
            notes=(
                f"Video inspection: {video_payload['sampled_frames_count']} sampled frame(s) "
                f"at {video_payload['sample_fps']} FPS; {video_payload['total_unique_tracks']} unique candidate track(s)."
            ),
        )
        db.add(insp)
        db.flush()
        for det in dedup_detections:
            x1, y1, x2, y2 = det["bbox_xyxy"]
            db.add(DetectionResult(
                inspection_id=insp.id,
                class_id=det["class_id"],
                class_name=det["class_name"],
                description=det["description"],
                confidence=det["confidence"],
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
                area_ratio=det["area_ratio"],
            ))
        db.commit()
        db.refresh(insp)
        inspection_id = insp.id
        created_at = insp.created_at
    else:
        video_path.unlink(missing_ok=True)

    return VideoDetectResponse(
        inspection_id=inspection_id,
        original_filename=orig_name,
        annotated_filename=ann_name,
        representative_frame_url=f"/api/files/annotated/{ann_name}",
        model_version=video_payload["model_version"],
        device=video_payload["device"],
        conf_threshold=video_payload["conf_threshold"],
        iou_threshold=video_payload["iou_threshold"],
        native_fps=video_payload["native_fps"],
        sample_fps=video_payload["sample_fps"],
        max_frames=video_payload["max_frames"],
        sampled_frames_count=video_payload["sampled_frames_count"],
        image_width=video_payload["image_width"],
        image_height=video_payload["image_height"],
        inference_time_ms=video_payload["inference_time_ms"],
        raw_frame_detections=video_payload["raw_frame_detections"],
        total_unique_tracks=video_payload["total_unique_tracks"],
        class_counts=video_payload["class_counts"],
        tracks=video_payload["tracks"],
        detections=dedup_detections,
        frames=video_payload["frames"],
        prioritisation=prio,
        created_at=created_at,
    )


@app.get("/api/detections")
def list_detections(
    priority: Optional[str] = Query(None),
    class_name: Optional[str] = Query(None),
    search: Optional[str] = Query(None),
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
) -> list[dict[str, Any]]:
    return list_inspections(priority=priority, class_name=class_name, search=search, limit=limit, offset=offset, db=db)


@app.get("/api/inspections")
def list_inspections(
    priority: Optional[str] = Query(None),
    class_name: Optional[str] = Query(None),
    search: Optional[str] = Query(None),
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
) -> list[dict[str, Any]]:
    rows = db.query(Inspection).order_by(Inspection.created_at.desc(), Inspection.id.desc()).all()
    results = []
    term = (search or "").strip().lower()
    for insp in rows:
        serialized = _serialize_inspection(insp)
        if priority and serialized["priority_label"] != priority:
            continue
        if class_name and serialized["class_counts"].get(class_name, 0) == 0:
            continue
        if term:
            haystack = " ".join([
                serialized["original_filename"],
                serialized["location_name"] or "",
                serialized["priority_label"],
                serialized["status"],
                serialized["notes"] or "",
            ]).lower()
            if term not in haystack:
                continue
        results.append(serialized)
    return results[offset : offset + limit]


@app.post("/api/inspections", status_code=201)
def create_inspection(payload: InspectionCreate, db: Session = Depends(get_db)) -> dict[str, Any]:
    prio_label = payload.priority_label
    prio_score = payload.priority_score
    if prio_label is None or prio_score is None:
        computed = compute_maintenance_priority(
            [d.model_dump() for d in payload.detections],
            road_importance=payload.road_importance,
        )
        prio_label = prio_label or computed.priority_label
        prio_score = prio_score if prio_score is not None else computed.decision_support_score

    insp = Inspection(
        original_filename=Path(payload.original_filename).name,
        annotated_filename=Path(payload.annotated_filename).name,
        model_version=payload.model_version,
        conf_threshold=payload.conf_threshold,
        iou_threshold=payload.iou_threshold,
        inference_time_ms=payload.inference_time_ms,
        image_width=payload.image_width,
        image_height=payload.image_height,
        total_detections=len(payload.detections),
        location_source=payload.location_source,
        location_name=payload.location_name,
        latitude=payload.latitude,
        longitude=payload.longitude,
        road_importance=payload.road_importance,
        priority_label=prio_label,
        priority_score=prio_score,
        status=payload.status,
        notes=payload.notes,
    )
    db.add(insp)
    db.flush()
    for det in payload.detections:
        x1, y1, x2, y2 = det.bbox_xyxy
        db.add(DetectionResult(
            inspection_id=insp.id,
            class_id=det.class_id,
            class_name=det.class_name,
            description=det.description or CLASS_DESCRIPTIONS.get(det.class_name, det.class_name),
            confidence=det.confidence,
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
            area_ratio=det.area_ratio,
        ))
    db.commit()
    db.refresh(insp)
    return _serialize_inspection(insp)


@app.get("/api/inspections/{inspection_id}")
def get_inspection(inspection_id: int, db: Session = Depends(get_db)) -> dict[str, Any]:
    insp = db.get(Inspection, inspection_id)
    if insp is None:
        raise HTTPException(status_code=404, detail="Inspection not found.")
    return _serialize_inspection(insp)


@app.patch("/api/inspections/{inspection_id}")
def update_inspection(inspection_id: int, payload: InspectionPatch, db: Session = Depends(get_db)) -> dict[str, Any]:
    insp = db.get(Inspection, inspection_id)
    if insp is None:
        raise HTTPException(status_code=404, detail="Inspection not found.")
    if payload.status is not None:
        insp.status = payload.status
    if payload.notes is not None:
        insp.notes = payload.notes
    if payload.location_name is not None:
        insp.location_name = payload.location_name
    if payload.road_importance is not None:
        insp.road_importance = payload.road_importance
    insp.updated_at = utc_now()
    db.commit()
    db.refresh(insp)
    return _serialize_inspection(insp)


@app.delete("/api/inspections/{inspection_id}", status_code=204)
def delete_inspection(inspection_id: int, db: Session = Depends(get_db)) -> None:
    insp = db.get(Inspection, inspection_id)
    if insp is None:
        raise HTTPException(status_code=404, detail="Inspection not found.")
    db.delete(insp)
    db.commit()


@app.get("/api/analytics/summary")
def analytics_summary(db: Session = Depends(get_db)) -> dict[str, Any]:
    rows = db.query(Inspection).order_by(Inspection.created_at.desc(), Inspection.id.desc()).all()
    priority_breakdown = {
        "Urgent review": 0,
        "High": 0,
        "Medium": 0,
        "Low": 0,
        "None Detected": 0,
    }
    class_breakdown = {name: 0 for name in CLASS_DESCRIPTIONS}
    total_detections = 0
    latencies = []
    recent = []

    for idx, insp in enumerate(rows):
        serialized = _serialize_inspection(insp)
        p_label = serialized["priority_label"]
        priority_breakdown[p_label] = priority_breakdown.get(p_label, 0) + 1
        for cls_name, cnt in serialized["class_counts"].items():
            class_breakdown[cls_name] = class_breakdown.get(cls_name, 0) + cnt
        total_detections += serialized["total_detections"]
        if insp.inference_time_ms > 0:
            latencies.append(insp.inference_time_ms)
        if idx < 10:
            recent.append(serialized)

    return {
        "total_inspections": len(rows),
        "total_detections": total_detections,
        "average_inference_ms": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
        "priority_breakdown": priority_breakdown,
        "class_breakdown": class_breakdown,
        "recent_inspections": recent,
    }


@app.get("/api/files/{folder}/{filename}")
def get_stored_file(folder: str, filename: str) -> FileResponse:
    base_dir = ALLOWED_STORAGE_FOLDERS.get(folder)
    if base_dir is None:
        raise HTTPException(status_code=404, detail="Storage folder not found.")
    if not filename or Path(filename).name != filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid filename.")
    target = (base_dir / filename).resolve()
    if not target.is_relative_to(base_dir.resolve()) or not target.is_file():
        raise HTTPException(status_code=404, detail="File not found.")
    return FileResponse(target)
