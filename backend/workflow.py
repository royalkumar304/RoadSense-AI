"""Review workflow, repair evidence, maintenance queue, and reviewed dataset export endpoints."""
import hashlib
import io
import json
import math
import uuid
import zipfile
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from backend.database import PROJECT_ROOT, get_db
from backend.models import ConfirmedPriority, Inspection, InspectionReview, ReviewEvent, utc_now
from ml.inference import CLASS_DESCRIPTIONS
from ml.prioritisation import compute_maintenance_priority

ORIGINALS = (PROJECT_ROOT / "data" / "originals").resolve()
CLASS_NAMES = ["D00", "D10", "D20", "D40"]
VALID_SPLITS = {"", "train", "val", "test"}
VALID_REPAIR_STATUSES = {"unassigned", "assigned", "in_progress", "repaired", "verified"}
VALID_PRIORITIES = {"None Detected", "Low", "Medium", "High", "Urgent review"}

router = APIRouter(tags=["workflow"])


class ReviewAnnotation(BaseModel):
    class_id: int
    bbox_xyxy: list[float] = Field(..., min_length=4, max_length=4)


class ReviewPayload(BaseModel):
    revision: int = 0
    reviewed: bool = False
    reviewer: str = ""
    group_id: str = ""
    dataset_split: str = ""
    conditions: list[str] = Field(default_factory=list)
    annotations: list[ReviewAnnotation] = Field(default_factory=list)
    verified_priority: str = ""
    priority_reason: str = ""
    assignment: str = ""
    repair_status: str = "unassigned"
    repair_notes: str = ""
    after_filename: str = ""


def _safe_filename(name: str) -> str:
    base = Path(name).name
    if not base or base != name or ".." in base or "/" in base or "\\" in base:
        raise HTTPException(status_code=400, detail="Invalid filename.")
    return base


def _image_sha256(filename: str) -> str:
    if not filename:
        return ""
    candidate = (ORIGINALS / Path(filename).name).resolve()
    if not candidate.is_relative_to(ORIGINALS.resolve()) or not candidate.is_file():
        return ""
    return hashlib.sha256(candidate.read_bytes()).hexdigest()


def _annotations_to_prioritisation(
    annotations: list[dict[str, Any]],
    image_width: int,
    image_height: int,
    road_importance: str,
    verified_priority: str,
) -> dict[str, Any]:
    area = float(max(1, image_width * image_height))
    det_dicts = []
    for ann in annotations:
        x1, y1, x2, y2 = ann["bbox_xyxy"]
        cls_id = int(ann["class_id"])
        cls_name = CLASS_NAMES[cls_id]
        det_dicts.append({
            "class_id": cls_id,
            "class_name": cls_name,
            "description": CLASS_DESCRIPTIONS.get(cls_name, cls_name),
            "area_ratio": max(0.0, (x2 - x1) * (y2 - y1)) / area,
        })
    override = verified_priority.strip() or None
    return compute_maintenance_priority(
        det_dicts,
        road_importance=road_importance or "local",
        human_severity_override=override,
    ).to_dict()


def _review_response(inspection: Inspection, review: Optional[InspectionReview]) -> dict[str, Any]:
    if review is None:
        annotations = [
            {"class_id": d.class_id, "bbox_xyxy": [d.x1, d.y1, d.x2, d.y2]}
            for d in inspection.detections
        ]
        data = {
            "revision": 0,
            "reviewed": False,
            "reviewer": "",
            "group_id": "",
            "dataset_split": "",
            "conditions": [],
            "annotations": annotations,
            "verified_priority": "",
            "priority_reason": "",
            "assignment": "",
            "repair_status": "unassigned",
            "repair_notes": "",
            "after_filename": "",
            "after_image_url": None,
            "updated_at": inspection.updated_at.isoformat() if inspection.updated_at else None,
        }
    else:
        annotations = json.loads(review.annotations_json or "[]")
        after_name = review.after_filename or ""
        data = {
            "revision": review.revision,
            "reviewed": review.reviewed,
            "reviewer": review.reviewer,
            "group_id": review.group_id,
            "dataset_split": review.dataset_split,
            "conditions": json.loads(review.conditions_json or "[]"),
            "annotations": annotations,
            "verified_priority": review.verified_priority,
            "priority_reason": review.priority_reason,
            "assignment": review.assignment,
            "repair_status": review.repair_status,
            "repair_notes": review.repair_notes,
            "after_filename": after_name,
            "after_image_url": f"/api/files/originals/{after_name}" if after_name else None,
            "updated_at": review.updated_at.isoformat() if review.updated_at else None,
        }
    data["prioritisation"] = _annotations_to_prioritisation(
        data["annotations"],
        inspection.image_width,
        inspection.image_height,
        inspection.road_importance,
        data["verified_priority"],
    )
    return data


def restore_confirmed_priorities(db: Session) -> None:
    """Backfill ConfirmedPriority records from persisted reviewed events."""
    inspections = db.query(Inspection).all()
    for insp in inspections:
        if insp.confirmed_priority is not None:
            continue
        events = (
            db.query(ReviewEvent)
            .filter(ReviewEvent.inspection_id == insp.id)
            .order_by(ReviewEvent.revision.desc())
            .all()
        )
        for event in events:
            payload = json.loads(event.review_json)
            if payload.get("reviewed"):
                prio = _annotations_to_prioritisation(
                    payload.get("annotations", []),
                    insp.image_width,
                    insp.image_height,
                    insp.road_importance,
                    payload.get("verified_priority", ""),
                )
                db.add(ConfirmedPriority(
                    inspection_id=insp.id,
                    priority_label=prio["priority_label"],
                    revision=event.revision,
                ))
                break
        else:
            if insp.review and insp.review.reviewed:
                prio = _annotations_to_prioritisation(
                    json.loads(insp.review.annotations_json or "[]"),
                    insp.image_width,
                    insp.image_height,
                    insp.road_importance,
                    insp.review.verified_priority,
                )
                db.add(ConfirmedPriority(
                    inspection_id=insp.id,
                    priority_label=prio["priority_label"],
                    revision=insp.review.revision,
                ))
    db.flush()


@router.get("/api/inspections/{inspection_id}/review")
def get_review(inspection_id: int, db: Session = Depends(get_db)) -> dict[str, Any]:
    insp = db.get(Inspection, inspection_id)
    if insp is None:
        raise HTTPException(status_code=404, detail="Inspection not found.")
    return _review_response(insp, insp.review)


@router.put("/api/inspections/{inspection_id}/review")
def save_review(inspection_id: int, payload: ReviewPayload, db: Session = Depends(get_db)) -> dict[str, Any]:
    insp = db.get(Inspection, inspection_id)
    if insp is None:
        raise HTTPException(status_code=404, detail="Inspection not found.")

    review = insp.review
    current_rev = review.revision if review else 0
    if payload.revision != current_rev:
        raise HTTPException(status_code=409, detail="Review revision conflict; refresh and retry.")

    if payload.dataset_split not in VALID_SPLITS:
        raise HTTPException(status_code=422, detail="Invalid dataset split.")
    if payload.repair_status not in VALID_REPAIR_STATUSES:
        raise HTTPException(status_code=422, detail="Invalid repair status.")
    if payload.reviewed and not payload.reviewer.strip():
        raise HTTPException(status_code=422, detail="Confirmed review requires a reviewer name.")
    if payload.repair_status in {"repaired", "verified"} and (
        not payload.reviewed or not payload.assignment.strip() or not payload.after_filename.strip()
    ):
        raise HTTPException(
            status_code=422,
            detail="Repaired/verified status requires a confirmed review, team assignment, and repair evidence.",
        )
    if payload.verified_priority.strip():
        if payload.verified_priority not in VALID_PRIORITIES or not payload.priority_reason.strip():
            raise HTTPException(status_code=422, detail="Verified priority requires a valid label and priority reason.")

    w, h = insp.image_width, insp.image_height
    clean_annotations: list[dict[str, Any]] = []
    for ann in payload.annotations:
        if ann.class_id not in {0, 1, 2, 3}:
            raise HTTPException(status_code=422, detail="Annotation class_id must be 0..3.")
        x1, y1, x2, y2 = ann.bbox_xyxy
        if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
            raise HTTPException(status_code=422, detail="Annotation bounding box out of image bounds.")
        clean_annotations.append({"class_id": ann.class_id, "bbox_xyxy": [float(x1), float(y1), float(x2), float(y2)]})

    digest = _image_sha256(insp.original_filename)
    if payload.group_id.strip() and payload.dataset_split:
        conflict = (
            db.query(InspectionReview)
            .filter(
                InspectionReview.inspection_id != inspection_id,
                InspectionReview.group_id == payload.group_id.strip(),
                InspectionReview.dataset_split != "",
                InspectionReview.dataset_split != payload.dataset_split,
            )
            .first()
        )
        if conflict:
            raise HTTPException(status_code=409, detail="Scene group cannot cross dataset splits.")

    if digest and payload.dataset_split:
        hash_conflict = (
            db.query(InspectionReview)
            .filter(
                InspectionReview.inspection_id != inspection_id,
                InspectionReview.image_sha256 == digest,
                InspectionReview.dataset_split != "",
                InspectionReview.dataset_split != payload.dataset_split,
            )
            .first()
        )
        if hash_conflict:
            raise HTTPException(status_code=409, detail="Identical image content cannot cross dataset splits.")

    new_rev = current_rev + 1
    if review is None:
        review = InspectionReview(inspection_id=inspection_id)
        db.add(review)

    review.revision = new_rev
    review.reviewed = payload.reviewed
    review.reviewer = payload.reviewer.strip()
    review.group_id = payload.group_id.strip()
    review.dataset_split = payload.dataset_split
    review.conditions_json = json.dumps(payload.conditions)
    review.annotations_json = json.dumps(clean_annotations)
    review.verified_priority = payload.verified_priority.strip()
    review.priority_reason = payload.priority_reason.strip()
    review.assignment = payload.assignment.strip()
    review.repair_status = payload.repair_status
    review.repair_notes = payload.repair_notes.strip()
    review.after_filename = Path(payload.after_filename).name if payload.after_filename.strip() else ""
    review.image_sha256 = digest
    review.updated_at = utc_now()

    snapshot = {
        "revision": new_rev,
        "reviewed": review.reviewed,
        "reviewer": review.reviewer,
        "group_id": review.group_id,
        "dataset_split": review.dataset_split,
        "conditions": payload.conditions,
        "annotations": clean_annotations,
        "verified_priority": review.verified_priority,
        "priority_reason": review.priority_reason,
        "assignment": review.assignment,
        "repair_status": review.repair_status,
        "repair_notes": review.repair_notes,
        "after_filename": review.after_filename,
    }
    db.add(ReviewEvent(inspection_id=inspection_id, revision=new_rev, review_json=json.dumps(snapshot)))

    prio = _annotations_to_prioritisation(
        clean_annotations, w, h, insp.road_importance, review.verified_priority
    )
    if payload.reviewed:
        confirmed = db.get(ConfirmedPriority, inspection_id)
        if confirmed is None:
            confirmed = ConfirmedPriority(
                inspection_id=inspection_id,
                priority_label=prio["priority_label"],
                revision=new_rev,
            )
            db.add(confirmed)
        else:
            confirmed.priority_label = prio["priority_label"]
            confirmed.revision = new_rev
            confirmed.updated_at = utc_now()
        insp.status = "reviewed"

    db.commit()
    db.refresh(review)
    return _review_response(insp, review)


@router.get("/api/inspections/{inspection_id}/review/events")
def get_review_events(inspection_id: int, db: Session = Depends(get_db)) -> list[dict[str, Any]]:
    insp = db.get(Inspection, inspection_id)
    if insp is None:
        raise HTTPException(status_code=404, detail="Inspection not found.")
    events = (
        db.query(ReviewEvent)
        .filter(ReviewEvent.inspection_id == inspection_id)
        .order_by(ReviewEvent.revision.desc())
        .all()
    )
    return [
        {
            "revision": ev.revision,
            "created_at": ev.created_at.isoformat() if ev.created_at else None,
            "review": json.loads(ev.review_json),
        }
        for ev in events
    ]


@router.post("/api/repair-evidence")
async def upload_repair_evidence(file: UploadFile = File(...)) -> dict[str, str]:
    raw = await file.read()
    if not raw or len(raw) > 15 * 1024 * 1024:
        raise HTTPException(status_code=422, detail="Empty or oversized repair evidence image.")
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=422, detail="Invalid or corrupted image file.")

    ext = Path(file.filename or "evidence.png").suffix.lower()
    if ext not in {".jpg", ".jpeg", ".png"}:
        ext = ".png"
    ORIGINALS.mkdir(parents=True, exist_ok=True)
    safe_name = f"evidence_{uuid.uuid4().hex}{ext}"
    (ORIGINALS / safe_name).write_bytes(raw)
    return {"filename": safe_name, "url": f"/api/files/originals/{safe_name}"}


@router.get("/api/maintenance")
def list_maintenance(db: Session = Depends(get_db)) -> dict[str, Any]:
    inspections = db.query(Inspection).order_by(Inspection.created_at.desc()).all()
    items = []
    scenes = set()
    for insp in inspections:
        rev = insp.review
        scene_key = rev.group_id if (rev and rev.group_id) else f"inspection:{insp.id}"
        scenes.add(scene_key)
        confirmed_label = (
            insp.confirmed_priority.priority_label
            if insp.confirmed_priority is not None
            else insp.priority_label
        )
        items.append({
            "inspection_id": insp.id,
            "original_filename": insp.original_filename,
            "location_name": insp.location_name,
            "confirmed_priority_label": confirmed_label,
            "model_priority_label": insp.priority_label,
            "review": _review_response(insp, rev),
        })
    return {"items": items, "unique_scene_count": len(scenes)}


@router.get("/api/datasets/reviewed/export")
def export_reviewed_dataset(db: Session = Depends(get_db)) -> StreamingResponse:
    reviews = (
        db.query(InspectionReview)
        .filter(InspectionReview.reviewed.is_(True))
        .filter(InspectionReview.dataset_split.in_(["train", "val", "test"]))
        .order_by(InspectionReview.inspection_id.asc())
        .all()
    )
    if not reviews:
        raise HTTPException(status_code=404, detail="No reviewed inspections allocated to train/val/test.")

    seen_hashes: set[str] = set()
    manifest_rows: list[dict[str, Any]] = []
    buf = io.BytesIO()

    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for rev in reviews:
            insp = rev.inspection
            orig_path = (ORIGINALS / Path(insp.original_filename).name).resolve()
            if not orig_path.is_relative_to(ORIGINALS.resolve()) or not orig_path.is_file():
                raise HTTPException(status_code=404, detail=f"Missing source image for inspection {insp.id}.")
            raw_bytes = orig_path.read_bytes()
            digest = hashlib.sha256(raw_bytes).hexdigest()
            if digest in seen_hashes:
                raise HTTPException(status_code=409, detail="Duplicate image content across reviewed dataset.")
            seen_hashes.add(digest)

            split = rev.dataset_split
            ext = orig_path.suffix.lower() or ".png"
            rel_img = f"images/{split}/inspection_{insp.id}{ext}"
            rel_lbl = f"labels/{split}/inspection_{insp.id}.txt"
            annotations = json.loads(rev.annotations_json or "[]")
            w, h = insp.image_width, insp.image_height
            lines = []
            for ann in annotations:
                c = ann["class_id"]
                x1, y1, x2, y2 = ann["bbox_xyxy"]
                lines.append(f"{c} {(x1+x2)/2/w:.8f} {(y1+y2)/2/h:.8f} {(x2-x1)/w:.8f} {(y2-y1)/h:.8f}")

            archive.writestr(rel_img, raw_bytes)
            archive.writestr(rel_lbl, "\n".join(lines) + ("\n" if lines else ""))

            manifest_rows.append({
                "inspection_id": insp.id,
                "image": rel_img,
                "sha256": digest,
                "review": {
                    "reviewed": rev.reviewed,
                    "reviewer": rev.reviewer,
                    "group_id": rev.group_id or f"inspection_{insp.id}",
                    "dataset_split": split,
                    "conditions": json.loads(rev.conditions_json or "[]"),
                    "annotations": annotations,
                },
            })

        archive.writestr("manifest.json", json.dumps(manifest_rows, indent=2))

    buf.seek(0)
    return StreamingResponse(
        buf,
        media_type="application/zip",
        headers={"Content-Disposition": "attachment; filename=roadsense_reviewed_export.zip"},
    )


@router.get("/api/inspections/{inspection_id}/nearby")
def nearby_inspections(inspection_id: int, db: Session = Depends(get_db)) -> list[dict[str, Any]]:
    target = db.get(Inspection, inspection_id)
    if target is None:
        raise HTTPException(status_code=404, detail="Inspection not found.")
    if target.latitude is None or target.longitude is None:
        return []
    others = (
        db.query(Inspection)
        .filter(
            Inspection.id != inspection_id,
            Inspection.latitude.isnot(None),
            Inspection.longitude.isnot(None),
        )
        .all()
    )
    ranked = []
    for item in others:
        dist = math.hypot(item.latitude - target.latitude, item.longitude - target.longitude)
        ranked.append((dist, item))
    ranked.sort(key=lambda pair: pair[0])
    return [
        {
            "id": item.id,
            "original_filename": item.original_filename,
            "location_name": item.location_name,
            "latitude": item.latitude,
            "longitude": item.longitude,
            "priority_label": item.confirmed_priority.priority_label if item.confirmed_priority else item.priority_label,
        }
        for _, item in ranked[:10]
    ]
