"""Pydantic request and response schemas for RoadSense AI."""
from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, Field


class DetectionItem(BaseModel):
    class_id: int = Field(..., ge=0, le=3)
    class_name: str
    description: str = ""
    confidence: float = Field(..., ge=0.0, le=1.0)
    bbox_xyxy: list[float] = Field(..., min_length=4, max_length=4)
    bbox_norm: Optional[list[float]] = None
    area_ratio: float = Field(0.0, ge=0.0, le=1.0)


class PrioritisationSchema(BaseModel):
    priority_label: str
    decision_support_score: float
    factors: dict[str, Any]
    disclaimer: str


class DetectResponse(BaseModel):
    inspection_id: Optional[int] = None
    original_filename: str
    annotated_filename: str
    original_image_url: str
    annotated_image_url: str
    model_version: str
    device: str
    conf_threshold: float
    iou_threshold: float
    image_width: int
    image_height: int
    inference_time_ms: float
    total_detections: int
    class_counts: dict[str, int]
    detections: list[DetectionItem]
    prioritisation: PrioritisationSchema
    created_at: Optional[datetime] = None


class VideoTrackItem(BaseModel):
    candidate_track_id: int
    class_name: str
    first_timestamp_sec: float
    last_timestamp_sec: float
    observations: int


class VideoFrameItem(BaseModel):
    frame_index: int
    timestamp_sec: float
    inference_time_ms: float
    total_detections: int
    class_counts: dict[str, int]
    detections: list[DetectionItem]


class VideoDetectResponse(BaseModel):
    inspection_id: Optional[int] = None
    original_filename: str
    annotated_filename: str
    representative_frame_url: str
    model_version: str
    device: str
    conf_threshold: float
    iou_threshold: float
    native_fps: float
    sample_fps: float
    max_frames: int
    sampled_frames_count: int
    image_width: int
    image_height: int
    inference_time_ms: float
    raw_frame_detections: int
    total_unique_tracks: int
    class_counts: dict[str, int]
    tracks: list[VideoTrackItem]
    detections: list[DetectionItem]
    frames: list[VideoFrameItem]
    prioritisation: PrioritisationSchema
    created_at: Optional[datetime] = None


class InspectionCreate(BaseModel):
    original_filename: str = Field(..., min_length=1, max_length=255)
    annotated_filename: str = Field(..., min_length=1, max_length=255)
    model_version: str = Field("unknown", max_length=128)
    conf_threshold: float = Field(0.25, ge=0.01, le=1.0)
    iou_threshold: float = Field(0.45, ge=0.01, le=1.0)
    inference_time_ms: float = Field(0.0, ge=0.0)
    image_width: int = Field(..., gt=0)
    image_height: int = Field(..., gt=0)
    location_source: Optional[str] = Field(None, max_length=64)
    location_name: Optional[str] = Field(None, max_length=255)
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    road_importance: str = Field("local", max_length=32)
    priority_label: Optional[str] = Field(None, max_length=32)
    priority_score: Optional[float] = None
    status: str = Field("pending", max_length=32)
    notes: Optional[str] = None
    detections: list[DetectionItem] = Field(default_factory=list)


class InspectionPatch(BaseModel):
    status: Optional[str] = Field(None, max_length=32)
    notes: Optional[str] = None
    location_name: Optional[str] = Field(None, max_length=255)
    road_importance: Optional[str] = Field(None, max_length=32)


class HealthResponse(BaseModel):
    status: str
    database_connected: bool
    model_loaded: bool
    device: str
    timestamp: str


class ModelStatusResponse(BaseModel):
    model_loaded: bool
    model_available: bool
    model_version: Optional[str] = None
    architecture: Optional[str] = None
    classes: dict[str, str]
    device: str
    checkpoint_bytes: Optional[int] = None
    parameter_count: Optional[int] = None
    weights_configured: bool
    message: str
    error: Optional[str] = None
