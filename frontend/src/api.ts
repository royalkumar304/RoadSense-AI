import type {
  AnalyticsSummary,
  DetectResponse,
  HealthStatus,
  InspectionRecord,
  ModelStatus,
  VideoDetectResponse,
} from "./types";

const API_BASE = import.meta.env.VITE_API_BASE_URL || "";

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${url}`, init);
  if (!response.ok) {
    let detail = `Request failed (${response.status})`;
    try {
      const body = await response.json();
      if (body && typeof body.detail === "string") {
        detail = body.detail;
      }
    } catch {
      // Ignore non-JSON error body
    }
    throw new Error(detail);
  }
  if (response.status === 204) {
    return undefined as T;
  }
  return (await response.json()) as T;
}

export const api = {
  getHealth: () => requestJson<HealthStatus>("/api/health"),
  getModelStatus: () => requestJson<ModelStatus>("/api/model/status"),
  getAnalyticsSummary: () => requestJson<AnalyticsSummary>("/api/analytics/summary"),
  getInspections: (params?: { priority?: string; class_name?: string; search?: string }) => {
    const query = new URLSearchParams();
    if (params?.priority) query.set("priority", params.priority);
    if (params?.class_name) query.set("class_name", params.class_name);
    if (params?.search) query.set("search", params.search);
    const qs = query.toString();
    return requestJson<InspectionRecord[]>(`/api/inspections${qs ? `?${qs}` : ""}`);
  },
  getDetections: () => requestJson<InspectionRecord[]>("/api/detections"),
  runDetection: (formData: FormData) =>
    requestJson<DetectResponse>("/api/detect", {
      method: "POST",
      body: formData,
    }),
  runVideoDetection: (formData: FormData) =>
    requestJson<VideoDetectResponse>("/api/detect/video", {
      method: "POST",
      body: formData,
    }),
  updateInspection: (id: number, patch: { status?: string; notes?: string; location_name?: string }) =>
    requestJson<InspectionRecord>(`/api/inspections/${id}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(patch),
    }),
  deleteInspection: (id: number) =>
    requestJson<void>(`/api/inspections/${id}`, {
      method: "DELETE",
    }),
};
