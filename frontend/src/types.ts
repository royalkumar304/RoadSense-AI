export interface HealthStatus {
  status: string;
  database_connected: boolean;
  model_loaded: boolean;
  device: string;
  timestamp: string;
}

export interface ModelStatus {
  model_loaded: boolean;
  model_available: boolean;
  model_version: string | null;
  architecture: string | null;
  classes: Record<string, string>;
  device: string;
  checkpoint_bytes: number | null;
  parameter_count: number | null;
  weights_configured: boolean;
  message: string;
  error: string | null;
}

export interface DetectionItem {
  id?: number;
  class_id: number;
  class_name: string;
  description: string;
  confidence: number;
  bbox_xyxy: [number, number, number, number];
  bbox_norm?: number[];
  area_ratio: number;
}

export interface PrioritisationInfo {
  priority_label: string;
  decision_support_score: number;
  factors: Record<string, unknown>;
  disclaimer: string;
}

export interface DetectResponse {
  inspection_id: number | null;
  original_filename: string;
  annotated_filename: string;
  original_image_url: string;
  annotated_image_url: string;
  model_version: string;
  device: string;
  conf_threshold: number;
  iou_threshold: number;
  image_width: number;
  image_height: number;
  inference_time_ms: number;
  total_detections: number;
  class_counts: Record<string, number>;
  detections: DetectionItem[];
  prioritisation: PrioritisationInfo;
  created_at: string | null;
}

export interface VideoTrackItem {
  candidate_track_id: number;
  class_name: string;
  first_timestamp_sec: number;
  last_timestamp_sec: number;
  observations: number;
}

export interface VideoFrameItem {
  frame_index: number;
  timestamp_sec: number;
  inference_time_ms: number;
  total_detections: number;
  class_counts: Record<string, number>;
  detections: DetectionItem[];
}

export interface VideoDetectResponse {
  inspection_id: number | null;
  original_filename: string;
  annotated_filename: string;
  representative_frame_url: string;
  model_version: string;
  device: string;
  conf_threshold: number;
  iou_threshold: number;
  native_fps: number;
  sample_fps: number;
  max_frames: number;
  sampled_frames_count: number;
  image_width: number;
  image_height: number;
  inference_time_ms: number;
  raw_frame_detections: number;
  total_unique_tracks: number;
  class_counts: Record<string, number>;
  tracks: VideoTrackItem[];
  detections: DetectionItem[];
  frames: VideoFrameItem[];
  prioritisation: PrioritisationInfo;
  created_at: string | null;
}

export interface InspectionRecord {
  id: number;
  original_filename: string;
  annotated_filename: string;
  original_image_url: string;
  annotated_image_url: string;
  model_version: string;
  conf_threshold: number;
  iou_threshold: number;
  inference_time_ms: number;
  image_width: number;
  image_height: number;
  total_detections: number;
  location_source: string | null;
  location_name: string | null;
  latitude: number | null;
  longitude: number | null;
  road_importance: string;
  priority_label: string;
  model_priority_label: string;
  priority_score: number;
  priority_review_revision: number;
  status: string;
  notes: string | null;
  created_at: string | null;
  updated_at: string | null;
  class_counts: Record<string, number>;
  detections: DetectionItem[];
}

export interface AnalyticsSummary {
  total_inspections: number;
  total_detections: number;
  average_inference_ms: number;
  priority_breakdown: Record<string, number>;
  class_breakdown: Record<string, number>;
  recent_inspections: InspectionRecord[];
}
