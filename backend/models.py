"""SQLAlchemy ORM models for inspections, detections, and review workflows."""
from datetime import datetime, timezone

from sqlalchemy import Boolean, Column, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import relationship

from backend.database import Base


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Inspection(Base):
    __tablename__ = "inspections"

    id = Column(Integer, primary_key=True, index=True)
    original_filename = Column(String(255), nullable=False)
    annotated_filename = Column(String(255), nullable=False)
    model_version = Column(String(128), nullable=False, default="unknown")
    conf_threshold = Column(Float, nullable=False, default=0.25)
    iou_threshold = Column(Float, nullable=False, default=0.45)
    inference_time_ms = Column(Float, nullable=False, default=0.0)
    image_width = Column(Integer, nullable=False, default=0)
    image_height = Column(Integer, nullable=False, default=0)
    total_detections = Column(Integer, nullable=False, default=0)

    location_source = Column(String(64), nullable=True)
    location_name = Column(String(255), nullable=True)
    latitude = Column(Float, nullable=True)
    longitude = Column(Float, nullable=True)
    road_importance = Column(String(32), nullable=False, default="local")

    priority_label = Column(String(32), nullable=False, default="None Detected")
    priority_score = Column(Float, nullable=False, default=0.0)
    status = Column(String(32), nullable=False, default="pending")
    notes = Column(Text, nullable=True)

    created_at = Column(DateTime(timezone=True), nullable=False, default=utc_now)
    updated_at = Column(DateTime(timezone=True), nullable=False, default=utc_now, onupdate=utc_now)

    detections = relationship(
        "DetectionResult",
        back_populates="inspection",
        cascade="all, delete-orphan",
        order_by="DetectionResult.id",
    )
    review = relationship(
        "InspectionReview",
        back_populates="inspection",
        uselist=False,
        cascade="all, delete-orphan",
    )
    review_events = relationship(
        "ReviewEvent",
        back_populates="inspection",
        cascade="all, delete-orphan",
        order_by="ReviewEvent.revision.desc()",
    )
    confirmed_priority = relationship(
        "ConfirmedPriority",
        back_populates="inspection",
        uselist=False,
        cascade="all, delete-orphan",
    )


class DetectionResult(Base):
    __tablename__ = "detection_results"

    id = Column(Integer, primary_key=True, index=True)
    inspection_id = Column(Integer, ForeignKey("inspections.id", ondelete="CASCADE"), nullable=False, index=True)
    class_id = Column(Integer, nullable=False)
    class_name = Column(String(16), nullable=False, index=True)
    description = Column(String(128), nullable=False, default="")
    confidence = Column(Float, nullable=False)
    x1 = Column(Float, nullable=False)
    y1 = Column(Float, nullable=False)
    x2 = Column(Float, nullable=False)
    y2 = Column(Float, nullable=False)
    area_ratio = Column(Float, nullable=False, default=0.0)

    inspection = relationship("Inspection", back_populates="detections")


class InspectionReview(Base):
    __tablename__ = "inspection_reviews"

    id = Column(Integer, primary_key=True, index=True)
    inspection_id = Column(Integer, ForeignKey("inspections.id", ondelete="CASCADE"), nullable=False, unique=True)
    revision = Column(Integer, nullable=False, default=0)
    reviewed = Column(Boolean, nullable=False, default=False)
    reviewer = Column(String(128), nullable=False, default="")
    group_id = Column(String(128), nullable=False, default="")
    dataset_split = Column(String(16), nullable=False, default="")
    conditions_json = Column(Text, nullable=False, default="[]")
    annotations_json = Column(Text, nullable=False, default="[]")
    verified_priority = Column(String(32), nullable=False, default="")
    priority_reason = Column(Text, nullable=False, default="")
    assignment = Column(String(128), nullable=False, default="")
    repair_status = Column(String(32), nullable=False, default="unassigned")
    repair_notes = Column(Text, nullable=False, default="")
    after_filename = Column(String(255), nullable=False, default="")
    image_sha256 = Column(String(64), nullable=False, default="")
    updated_at = Column(DateTime(timezone=True), nullable=False, default=utc_now, onupdate=utc_now)

    inspection = relationship("Inspection", back_populates="review")


class ReviewEvent(Base):
    __tablename__ = "review_events"

    id = Column(Integer, primary_key=True, index=True)
    inspection_id = Column(Integer, ForeignKey("inspections.id", ondelete="CASCADE"), nullable=False, index=True)
    revision = Column(Integer, nullable=False)
    review_json = Column(Text, nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=False, default=utc_now)

    inspection = relationship("Inspection", back_populates="review_events")


class ConfirmedPriority(Base):
    __tablename__ = "confirmed_priorities"

    inspection_id = Column(Integer, ForeignKey("inspections.id", ondelete="CASCADE"), primary_key=True)
    priority_label = Column(String(32), nullable=False)
    revision = Column(Integer, nullable=False)
    updated_at = Column(DateTime(timezone=True), nullable=False, default=utc_now, onupdate=utc_now)

    inspection = relationship("Inspection", back_populates="confirmed_priority")
