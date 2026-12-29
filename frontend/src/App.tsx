import { useCallback, useEffect, useMemo, useState, type DragEvent } from "react";
import {
  Activity,
  AlertTriangle,
  BarChart3,
  CheckCircle2,
  Cpu,
  Database,
  History,
  Image as ImageIcon,
  Layers,
  Loader2,
  RefreshCw,
  Search,
  ShieldAlert,
  Trash2,
  UploadCloud,
  Video,
} from "lucide-react";
import { api } from "./api";
import type {
  AnalyticsSummary,
  DetectResponse,
  HealthStatus,
  InspectionRecord,
  ModelStatus,
  VideoDetectResponse,
} from "./types";

type TabId = "dashboard" | "detect" | "results" | "history" | "model";

const CLASS_META: Record<string, { label: string; color: string }> = {
  D00: { label: "Longitudinal Crack", color: "#38bdf8" },
  D10: { label: "Transverse Crack", color: "#fbbf24" },
  D20: { label: "Alligator Crack", color: "#fb923c" },
  D40: { label: "Pothole", color: "#f87171" },
};

function priorityBadgeClass(label: string): string {
  const norm = label.toLowerCase();
  if (norm.includes("urgent")) return "badge badge-urgent";
  if (norm === "high") return "badge badge-high";
  if (norm === "medium") return "badge badge-medium";
  if (norm === "low") return "badge badge-low";
  return "badge badge-none";
}

function formatDate(iso: string | null): string {
  if (!iso) return "—";
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleString();
}

function formatBytes(bytes: number | null): string {
  if (bytes == null) return "—";
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export default function App() {
  const [activeTab, setActiveTab] = useState<TabId>("dashboard");
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [modelStatus, setModelStatus] = useState<ModelStatus | null>(null);
  const [summary, setSummary] = useState<AnalyticsSummary | null>(null);
  const [inspections, setInspections] = useState<InspectionRecord[]>([]);
  const [loadingGlobal, setLoadingGlobal] = useState(true);
  const [globalError, setGlobalError] = useState<string | null>(null);

  // Image / Video Detection state
  const [mediaMode, setMediaMode] = useState<"image" | "video">("image");
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);
  const [confThreshold, setConfThreshold] = useState(0.25);
  const [iouThreshold, setIouThreshold] = useState(0.45);
  const [sampleFps, setSampleFps] = useState(1.0);
  const [maxFrames, setMaxFrames] = useState(30);
  const [roadImportance, setRoadImportance] = useState("local");
  const [locationName, setLocationName] = useState("");
  const [detecting, setDetecting] = useState(false);
  const [detectError, setDetectError] = useState<string | null>(null);
  const [latestDetection, setLatestDetection] = useState<DetectResponse | null>(null);
  const [latestVideoDetection, setLatestVideoDetection] = useState<VideoDetectResponse | null>(null);

  // History filters & detail selection
  const [searchTerm, setSearchTerm] = useState("");
  const [priorityFilter, setPriorityFilter] = useState("");
  const [classFilter, setClassFilter] = useState("");
  const [selectedRecord, setSelectedRecord] = useState<InspectionRecord | null>(null);
  const [notesDraft, setNotesDraft] = useState("");
  const [statusDraft, setStatusDraft] = useState("pending");
  const [savingRecord, setSavingRecord] = useState(false);

  const loadAll = useCallback(async () => {
    setLoadingGlobal(true);
    setGlobalError(null);
    try {
      const [h, m, s, list] = await Promise.all([
        api.getHealth(),
        api.getModelStatus(),
        api.getAnalyticsSummary(),
        api.getInspections({
          priority: priorityFilter || undefined,
          class_name: classFilter || undefined,
          search: searchTerm || undefined,
        }),
      ]);
      setHealth(h);
      setModelStatus(m);
      setSummary(s);
      setInspections(list);
    } catch (err) {
      setGlobalError(err instanceof Error ? err.message : "Failed to connect to RoadSense AI backend.");
    } finally {
      setLoadingGlobal(false);
    }
  }, [priorityFilter, classFilter, searchTerm]);

  useEffect(() => {
    void loadAll();
  }, [loadAll]);

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  const handleFileSelect = (file: File | null) => {
    if (!file) return;
    setDetectError(null);
    setSelectedFile(file);
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setPreviewUrl(URL.createObjectURL(file));
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragging(false);
    const file = e.dataTransfer.files?.[0] ?? null;
    handleFileSelect(file);
  };

  const handleSwitchMediaMode = (mode: "image" | "video") => {
    if (mode === mediaMode) return;
    setMediaMode(mode);
    setSelectedFile(null);
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setPreviewUrl(null);
    setDetectError(null);
  };

  const handleRunDetection = async () => {
    if (!selectedFile) return;
    setDetecting(true);
    setDetectError(null);
    try {
      const formData = new FormData();
      formData.append("file", selectedFile);
      formData.append("conf_threshold", String(confThreshold));
      formData.append("iou_threshold", String(iouThreshold));
      formData.append("road_importance", roadImportance);
      if (locationName.trim()) {
        formData.append("location_name", locationName.trim());
      }
      if (mediaMode === "video") {
        formData.append("sample_fps", String(sampleFps));
        formData.append("max_frames", String(maxFrames));
        const res = await api.runVideoDetection(formData);
        setLatestDetection(null);
        setLatestVideoDetection(res);
      } else {
        const res = await api.runDetection(formData);
        setLatestVideoDetection(null);
        setLatestDetection(res);
      }
      await loadAll();
      setActiveTab("results");
    } catch (err) {
      setDetectError(err instanceof Error ? err.message : "Detection request failed.");
    } finally {
      setDetecting(false);
    }
  };

  const openInspectionDetail = (rec: InspectionRecord) => {
    setSelectedRecord(rec);
    setNotesDraft(rec.notes ?? "");
    setStatusDraft(rec.status || "pending");
  };

  const handleSaveInspectionUpdate = async () => {
    if (!selectedRecord) return;
    setSavingRecord(true);
    try {
      const updated = await api.updateInspection(selectedRecord.id, {
        status: statusDraft,
        notes: notesDraft,
      });
      setSelectedRecord(updated);
      await loadAll();
    } finally {
      setSavingRecord(false);
    }
  };

  const handleDeleteInspection = async (id: number) => {
    await api.deleteInspection(id);
    if (selectedRecord?.id === id) setSelectedRecord(null);
    await loadAll();
  };

  const maxClassCount = useMemo(() => {
    if (!summary) return 1;
    return Math.max(1, ...Object.values(summary.class_breakdown));
  }, [summary]);

  const maxPriorityCount = useMemo(() => {
    if (!summary) return 1;
    return Math.max(1, ...Object.values(summary.priority_breakdown));
  }, [summary]);

  const navItems: { id: TabId; label: string; icon: typeof BarChart3 }[] = [
    { id: "dashboard", label: "Dashboard", icon: BarChart3 },
    { id: "detect", label: "Image & Video Detection", icon: UploadCloud },
    { id: "results", label: "Detection Results", icon: Layers },
    { id: "history", label: "History", icon: History },
    { id: "model", label: "Model Status", icon: Cpu },
  ];

  const activeResultSource = latestVideoDetection
    ? {
        title: latestVideoDetection.original_filename,
        annotatedUrl: latestVideoDetection.representative_frame_url,
        priorityLabel: latestVideoDetection.prioritisation.priority_label,
        priorityScore: latestVideoDetection.prioritisation.decision_support_score,
        disclaimer: latestVideoDetection.prioritisation.disclaimer,
        inferenceMs: latestVideoDetection.inference_time_ms,
        dimensions: `${latestVideoDetection.image_width} × ${latestVideoDetection.image_height}`,
        timestamp: latestVideoDetection.created_at,
        detections: latestVideoDetection.detections,
        videoSummary: {
          sampledFrames: latestVideoDetection.sampled_frames_count,
          sampleFps: latestVideoDetection.sample_fps,
          nativeFps: latestVideoDetection.native_fps,
          uniqueTracks: latestVideoDetection.total_unique_tracks,
          rawDetections: latestVideoDetection.raw_frame_detections,
          tracks: latestVideoDetection.tracks,
        },
      }
    : latestDetection
      ? {
          title: latestDetection.original_filename,
          annotatedUrl: latestDetection.annotated_image_url,
          priorityLabel: latestDetection.prioritisation.priority_label,
          priorityScore: latestDetection.prioritisation.decision_support_score,
          disclaimer: latestDetection.prioritisation.disclaimer,
          inferenceMs: latestDetection.inference_time_ms,
          dimensions: `${latestDetection.image_width} × ${latestDetection.image_height}`,
          timestamp: latestDetection.created_at,
          detections: latestDetection.detections,
          videoSummary: null,
        }
      : inspections[0]
        ? {
            title: inspections[0].original_filename,
            annotatedUrl: inspections[0].annotated_image_url,
            priorityLabel: inspections[0].priority_label,
            priorityScore: inspections[0].priority_score,
            disclaimer:
              "Decision-support score only (rule-based, not engineering-validated). Human inspection is required.",
            inferenceMs: inspections[0].inference_time_ms,
            dimensions: `${inspections[0].image_width} × ${inspections[0].image_height}`,
            timestamp: inspections[0].created_at,
            detections: inspections[0].detections,
            videoSummary: null,
          }
        : null;

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-icon">
            <Activity size={22} />
          </div>
          <div>
            <div className="brand-title">RoadSense AI</div>
            <div className="brand-tagline">AI-Powered Road Damage Detection &amp; Monitoring</div>
          </div>
        </div>

        <nav className="nav-list">
          {navItems.map((item) => {
            const Icon = item.icon;
            return (
              <button
                key={item.id}
                type="button"
                className={`nav-btn ${activeTab === item.id ? "active" : ""}`}
                onClick={() => setActiveTab(item.id)}
              >
                <Icon size={18} />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        <div className="sidebar-footer">
          <div className="status-row">
            <span style={{ color: "var(--text-secondary)" }}>API &amp; SQLite</span>
            <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
              <span className={`dot ${health?.database_connected ? "ok" : "err"}`} />
              {health?.database_connected ? "Connected" : "Offline"}
            </span>
          </div>
          <div className="status-row">
            <span style={{ color: "var(--text-secondary)" }}>RoadSense Model</span>
            <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
              <span className={`dot ${modelStatus?.model_available ? "ok" : "warn"}`} />
              {modelStatus?.model_available ? "Ready" : "Unavailable"}
            </span>
          </div>
          <div className="status-row">
            <span style={{ color: "var(--text-secondary)" }}>Compute</span>
            <span className="mono">{health?.device ?? "—"}</span>
          </div>
        </div>
      </aside>

      <div className="main-area">
        <header className="topbar">
          <div>
            <h1>{navItems.find((n) => n.id === activeTab)?.label}</h1>
            <p className="topbar-sub">
              YOLOv8 Road Damage Classification (D00, D10, D20, D40) &amp; Maintenance Prioritisation
            </p>
          </div>
          <button
            type="button"
            className="btn btn-secondary"
            onClick={() => void loadAll()}
            disabled={loadingGlobal}
          >
            <RefreshCw size={15} className={loadingGlobal ? "spinner" : ""} />
            Refresh
          </button>
        </header>

        <main className="content">
          {globalError && (
            <div className="banner error">
              <ShieldAlert size={18} style={{ flexShrink: 0, marginTop: 2 }} />
              <div>
                <strong>Backend Connection Error:</strong> {globalError}
              </div>
            </div>
          )}

          {modelStatus && !modelStatus.model_available && (
            <div className="banner">
              <AlertTriangle size={18} style={{ flexShrink: 0, marginTop: 2 }} />
              <div>
                <strong>RoadSense 4-Class Checkpoint Unavailable:</strong> {modelStatus.message}{" "}
                Inference is disabled until a trained 4-class checkpoint (<code>D00</code>,{" "}
                <code>D10</code>, <code>D20</code>, <code>D40</code>) is configured.
              </div>
            </div>
          )}

          {activeTab === "dashboard" && (
            <>
              <section className="kpi-grid">
                <div className="card">
                  <div className="kpi-label">Total Inspections</div>
                  <div className="kpi-value">{summary?.total_inspections ?? 0}</div>
                  <div className="kpi-foot">Persisted in SQLite database</div>
                </div>
                <div className="card">
                  <div className="kpi-label">Detected Road Defects</div>
                  <div className="kpi-value">{summary?.total_detections ?? 0}</div>
                  <div className="kpi-foot">Across D00, D10, D20, D40</div>
                </div>
                <div className="card">
                  <div className="kpi-label">High / Urgent Priority</div>
                  <div className="kpi-value" style={{ color: "var(--accent-rose)" }}>
                    {(summary?.priority_breakdown["High"] ?? 0) +
                      (summary?.priority_breakdown["Urgent review"] ?? 0)}
                  </div>
                  <div className="kpi-foot">
                    Medium: {summary?.priority_breakdown["Medium"] ?? 0} · Low:{" "}
                    {summary?.priority_breakdown["Low"] ?? 0}
                  </div>
                </div>
                <div className="card">
                  <div className="kpi-label">Mean Inference Latency</div>
                  <div className="kpi-value">{summary?.average_inference_ms ?? 0} ms</div>
                  <div className="kpi-foot">Device: {health?.device ?? "CPU"}</div>
                </div>
              </section>

              <section className="two-col">
                <div className="card">
                  <div className="card-header">
                    <h2 className="card-title">Damage Class Analytics</h2>
                    <span className="badge badge-none">Actual DB Counts</span>
                  </div>
                  <div className="chart-bars">
                    {Object.entries(CLASS_META).map(([code, meta]) => {
                      const count = summary?.class_breakdown[code] ?? 0;
                      const pct = Math.round((count / maxClassCount) * 100);
                      return (
                        <div className="bar-row" key={code}>
                          <span>
                            <strong className="mono">{code}</strong>{" "}
                            <span style={{ color: "var(--text-secondary)", fontSize: "0.78rem" }}>
                              {meta.label}
                            </span>
                          </span>
                          <div className="bar-track">
                            <div
                              className="bar-fill"
                              style={{ width: `${count === 0 ? 0 : pct}%`, background: meta.color }}
                            />
                          </div>
                          <span className="mono" style={{ textAlign: "right" }}>
                            {count}
                          </span>
                        </div>
                      );
                    })}
                  </div>
                </div>

                <div className="card">
                  <div className="card-header">
                    <h2 className="card-title">Priority Breakdown</h2>
                    <span className="badge badge-none">Rule-Based Triage</span>
                  </div>
                  <div className="chart-bars">
                    {[
                      { key: "Urgent review", color: "#f87171" },
                      { key: "High", color: "#fb923c" },
                      { key: "Medium", color: "#fbbf24" },
                      { key: "Low", color: "#38bdf8" },
                      { key: "None Detected", color: "#64748b" },
                    ].map((row) => {
                      const count = summary?.priority_breakdown[row.key] ?? 0;
                      const pct = Math.round((count / maxPriorityCount) * 100);
                      return (
                        <div className="bar-row" key={row.key}>
                          <span>{row.key}</span>
                          <div className="bar-track">
                            <div
                              className="bar-fill"
                              style={{ width: `${count === 0 ? 0 : pct}%`, background: row.color }}
                            />
                          </div>
                          <span className="mono" style={{ textAlign: "right" }}>
                            {count}
                          </span>
                        </div>
                      );
                    })}
                  </div>
                </div>
              </section>

              <section className="card">
                <div className="card-header">
                  <h2 className="card-title">Recent Inspections</h2>
                  <button
                    type="button"
                    className="btn btn-secondary"
                    onClick={() => setActiveTab("detect")}
                  >
                    <UploadCloud size={15} />
                    New Inspection
                  </button>
                </div>
                {!summary || summary.recent_inspections.length === 0 ? (
                  <div className="empty-state">
                    No inspections recorded yet. Upload a road image in <strong>Image Detection</strong>{" "}
                    once a compatible RoadSense checkpoint is loaded.
                  </div>
                ) : (
                  <div className="table-wrap">
                    <table>
                      <thead>
                        <tr>
                          <th>ID</th>
                          <th>Image</th>
                          <th>Location</th>
                          <th>Defects</th>
                          <th>Priority</th>
                          <th>Timestamp</th>
                        </tr>
                      </thead>
                      <tbody>
                        {summary.recent_inspections.map((rec) => (
                          <tr key={rec.id}>
                            <td className="mono">#{rec.id}</td>
                            <td>{rec.original_filename}</td>
                            <td>{rec.location_name || "Unspecified"}</td>
                            <td className="mono">{rec.total_detections}</td>
                            <td>
                              <span className={priorityBadgeClass(rec.priority_label)}>
                                {rec.priority_label}
                              </span>
                            </td>
                            <td>{formatDate(rec.created_at)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </section>
            </>
          )}

          {activeTab === "detect" && (
            <section className="two-col">
              <div className="card">
                <div className="card-header">
                  <h2 className="card-title">
                    {mediaMode === "video" ? "Upload Road Survey Video" : "Upload Road Surface Image"}
                  </h2>
                  <div style={{ display: "flex", gap: 8 }}>
                    <button
                      type="button"
                      className={`btn ${mediaMode === "image" ? "btn-primary" : "btn-secondary"}`}
                      style={{ padding: "6px 12px", fontSize: "0.78rem" }}
                      onClick={() => handleSwitchMediaMode("image")}
                    >
                      <ImageIcon size={14} /> Image
                    </button>
                    <button
                      type="button"
                      className={`btn ${mediaMode === "video" ? "btn-primary" : "btn-secondary"}`}
                      style={{ padding: "6px 12px", fontSize: "0.78rem" }}
                      onClick={() => handleSwitchMediaMode("video")}
                    >
                      <Video size={14} /> Video
                    </button>
                  </div>
                </div>

                <div
                  className={`dropzone ${dragging ? "dragging" : ""}`}
                  onDragOver={(e) => {
                    e.preventDefault();
                    setDragging(true);
                  }}
                  onDragLeave={() => setDragging(false)}
                  onDrop={handleDrop}
                  onClick={() => document.getElementById("roadsense-file-input")?.click()}
                >
                  <input
                    id="roadsense-file-input"
                    type="file"
                    accept={
                      mediaMode === "video"
                        ? ".mp4,.avi,.mov,.mkv,video/mp4,video/x-msvideo,video/quicktime,video/x-matroska"
                        : ".jpg,.jpeg,.png,image/jpeg,image/png"
                    }
                    style={{ display: "none" }}
                    onChange={(e) => handleFileSelect(e.target.files?.[0] ?? null)}
                  />
                  {mediaMode === "video" ? (
                    <Video size={36} color="#38bdf8" />
                  ) : (
                    <UploadCloud size={36} color="#38bdf8" />
                  )}
                  <p style={{ margin: "12px 0 4px", fontWeight: 600 }}>
                    {selectedFile
                      ? selectedFile.name
                      : mediaMode === "video"
                        ? "Drag & drop road video here, or click to browse"
                        : "Drag & drop road image here, or click to browse"}
                  </p>
                  <p style={{ margin: 0, fontSize: "0.82rem", color: "var(--text-secondary)" }}>
                    {mediaMode === "video"
                      ? "MP4, AVI, MOV, MKV · Max 50 MB · Sampled frames associated via IoU tracking"
                      : "JPG, JPEG, PNG · Max 15 MB · Validated via MIME type and OpenCV image decoding"}
                  </p>
                </div>

                <div className="form-grid">
                  {mediaMode === "video" && (
                    <>
                      <label className="field">
                        Sample FPS
                        <input
                          className="input"
                          type="number"
                          min={0.2}
                          max={10}
                          step={0.5}
                          value={sampleFps}
                          onChange={(e) => setSampleFps(Number(e.target.value))}
                        />
                      </label>
                      <label className="field">
                        Max Sampled Frames
                        <input
                          className="input"
                          type="number"
                          min={1}
                          max={30}
                          step={1}
                          value={maxFrames}
                          onChange={(e) => setMaxFrames(Number(e.target.value))}
                        />
                      </label>
                    </>
                  )}
                  <label className="field">
                    Confidence Threshold
                    <input
                      className="input"
                      type="number"
                      min={0.05}
                      max={0.95}
                      step={0.05}
                      value={confThreshold}
                      onChange={(e) => setConfThreshold(Number(e.target.value))}
                    />
                  </label>
                  <label className="field">
                    IoU Threshold
                    <input
                      className="input"
                      type="number"
                      min={0.1}
                      max={0.9}
                      step={0.05}
                      value={iouThreshold}
                      onChange={(e) => setIouThreshold(Number(e.target.value))}
                    />
                  </label>
                  <label className="field">
                    Road Classification
                    <select
                      className="select"
                      value={roadImportance}
                      onChange={(e) => setRoadImportance(e.target.value)}
                    >
                      <option value="local">Local Road (1.0×)</option>
                      <option value="collector">Collector (1.2×)</option>
                      <option value="arterial">Arterial (1.4×)</option>
                      <option value="highway">Highway (1.6×)</option>
                    </select>
                  </label>
                  <label className="field">
                    Location / Corridor (Optional)
                    <input
                      className="input"
                      type="text"
                      placeholder="e.g. NH-44 Sector 7"
                      value={locationName}
                      onChange={(e) => setLocationName(e.target.value)}
                    />
                  </label>
                </div>

                {detectError && (
                  <div className="banner error" style={{ marginTop: 16 }}>
                    <AlertTriangle size={18} style={{ flexShrink: 0 }} />
                    <span>{detectError}</span>
                  </div>
                )}

                <div style={{ marginTop: 18, display: "flex", gap: 12, alignItems: "center" }}>
                  <button
                    type="button"
                    className="btn btn-primary"
                    disabled={!selectedFile || detecting}
                    onClick={() => void handleRunDetection()}
                  >
                    {detecting ? <Loader2 size={16} className="spinner" /> : <Activity size={16} />}
                    {detecting
                      ? mediaMode === "video"
                        ? "Running Video Inference..."
                        : "Running Inference..."
                      : mediaMode === "video"
                        ? "Run Video Detection"
                        : "Run Detection"}
                  </button>
                  {selectedFile && (
                    <button
                      type="button"
                      className="btn btn-secondary"
                      onClick={() => {
                        setSelectedFile(null);
                        setPreviewUrl(null);
                        setDetectError(null);
                      }}
                    >
                      Clear
                    </button>
                  )}
                </div>
              </div>

              <div className="card">
                <div className="card-header">
                  <h2 className="card-title">
                    {mediaMode === "video" ? "Input Video Preview" : "Input Image Preview"}
                  </h2>
                  {selectedFile && (
                    <span className="mono" style={{ fontSize: "0.78rem", color: "var(--text-secondary)" }}>
                      {formatBytes(selectedFile.size)}
                    </span>
                  )}
                </div>
                <div className="preview-frame">
                  {previewUrl ? (
                    mediaMode === "video" ? (
                      <video
                        src={previewUrl}
                        controls
                        style={{ width: "100%", maxHeight: 440, display: "block" }}
                      />
                    ) : (
                      <img src={previewUrl} alt="Road preview" />
                    )
                  ) : (
                    <div className="empty-state">
                      {mediaMode === "video" ? (
                        <Video size={32} style={{ opacity: 0.45, marginBottom: 8 }} />
                      ) : (
                        <ImageIcon size={32} style={{ opacity: 0.45, marginBottom: 8 }} />
                      )}
                      <div>
                        {mediaMode === "video"
                          ? "Select a road video to preview it before running sampled frame detection."
                          : "Select a road image to preview it before running detection."}
                      </div>
                    </div>
                  )}
                </div>
              </div>
            </section>
          )}

          {activeTab === "results" && (
            <>
              {!activeResultSource ? (
                <div className="card empty-state">
                  No detection results available yet. Run an inspection from{" "}
                  <strong>Image Detection</strong> to inspect annotated bounding boxes and priority scores.
                </div>
              ) : (
                <section className="two-col">
                  <div className="card">
                    <div className="card-header">
                      <h2 className="card-title">Annotated Inspection Output</h2>
                      <span className={priorityBadgeClass(activeResultSource.priorityLabel)}>
                        {activeResultSource.priorityLabel}
                      </span>
                    </div>
                    <div className="preview-frame">
                      <img src={activeResultSource.annotatedUrl} alt={activeResultSource.title} />
                    </div>
                    <div
                      style={{
                        marginTop: 12,
                        display: "flex",
                        justifyContent: "space-between",
                        fontSize: "0.82rem",
                        color: "var(--text-secondary)",
                      }}
                    >
                      <span>Resolution: {activeResultSource.dimensions}</span>
                      <span>Latency: {activeResultSource.inferenceMs} ms</span>
                      <span>{formatDate(activeResultSource.timestamp)}</span>
                    </div>
                  </div>

                  <div className="card">
                    <div className="card-header">
                      <h2 className="card-title">Detected Defects &amp; Decision Support</h2>
                      <span className="mono" style={{ fontSize: "0.82rem" }}>
                        Score: {activeResultSource.priorityScore}
                      </span>
                    </div>
                    <p style={{ fontSize: "0.8rem", color: "var(--text-secondary)", marginTop: 0 }}>
                      {activeResultSource.disclaimer}
                    </p>
                    {activeResultSource.videoSummary && (
                      <div className="banner success" style={{ marginBottom: 14 }}>
                        <Video size={17} style={{ flexShrink: 0, marginTop: 2 }} />
                        <div>
                          <strong>Video Analysis:</strong> Sampled{" "}
                          {activeResultSource.videoSummary.sampledFrames} frame(s) at{" "}
                          {activeResultSource.videoSummary.sampleFps} FPS (source{" "}
                          {activeResultSource.videoSummary.nativeFps} FPS) ·{" "}
                          <strong>{activeResultSource.videoSummary.uniqueTracks}</strong> unique
                          candidate track(s) deduplicated from{" "}
                          {activeResultSource.videoSummary.rawDetections} raw frame detection(s).
                        </div>
                      </div>
                    )}
                    {activeResultSource.detections.length === 0 ? (
                      <div className="empty-state">
                        No defects detected above the selected confidence threshold.
                      </div>
                    ) : (
                      <div className="table-wrap">
                        <table>
                          <thead>
                            <tr>
                              <th>Class</th>
                              <th>Category</th>
                              <th>Confidence</th>
                              <th>Bounding Box (xyxy)</th>
                            </tr>
                          </thead>
                          <tbody>
                            {activeResultSource.detections.map((det, i) => (
                              <tr key={`${det.class_name}-${i}`}>
                                <td className="mono">
                                  <strong>{det.class_name}</strong>
                                </td>
                                <td>{det.description}</td>
                                <td className="mono">{(det.confidence * 100).toFixed(1)}%</td>
                                <td className="mono" style={{ fontSize: "0.78rem" }}>
                                  [{det.bbox_xyxy.map((v) => Math.round(v)).join(", ")}]
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    )}
                    {activeResultSource.videoSummary &&
                      activeResultSource.videoSummary.tracks.length > 0 && (
                        <div style={{ marginTop: 20 }}>
                          <h3 className="card-title" style={{ marginBottom: 10 }}>
                            Candidate Defect Tracks (Adjacent-Frame Association)
                          </h3>
                          <div className="table-wrap">
                            <table>
                              <thead>
                                <tr>
                                  <th>Track ID</th>
                                  <th>Class</th>
                                  <th>Observations</th>
                                  <th>Time Span (s)</th>
                                </tr>
                              </thead>
                              <tbody>
                                {activeResultSource.videoSummary.tracks.map((tr) => (
                                  <tr key={tr.candidate_track_id}>
                                    <td className="mono">#{tr.candidate_track_id}</td>
                                    <td className="mono">
                                      <strong>{tr.class_name}</strong>
                                    </td>
                                    <td className="mono">{tr.observations}</td>
                                    <td className="mono">
                                      {tr.first_timestamp_sec}s – {tr.last_timestamp_sec}s
                                    </td>
                                  </tr>
                                ))}
                              </tbody>
                            </table>
                          </div>
                        </div>
                      )}
                  </div>
                </section>
              )}
            </>
          )}

          {activeTab === "history" && (
            <>
              <div className="card">
                <div className="form-grid" style={{ marginTop: 0 }}>
                  <label className="field">
                    Search Inspections
                    <div style={{ position: "relative", display: "flex", alignItems: "center" }}>
                      <Search
                        size={15}
                        style={{ position: "absolute", left: 10, color: "var(--text-muted)" }}
                      />
                      <input
                        className="input"
                        style={{ paddingLeft: 32, width: "100%" }}
                        placeholder="Filename, location, notes..."
                        value={searchTerm}
                        onChange={(e) => setSearchTerm(e.target.value)}
                      />
                    </div>
                  </label>
                  <label className="field">
                    Filter by Priority
                    <select
                      className="select"
                      value={priorityFilter}
                      onChange={(e) => setPriorityFilter(e.target.value)}
                    >
                      <option value="">All Priorities</option>
                      <option value="Urgent review">Urgent review</option>
                      <option value="High">High</option>
                      <option value="Medium">Medium</option>
                      <option value="Low">Low</option>
                      <option value="None Detected">None Detected</option>
                    </select>
                  </label>
                  <label className="field">
                    Filter by Damage Class
                    <select
                      className="select"
                      value={classFilter}
                      onChange={(e) => setClassFilter(e.target.value)}
                    >
                      <option value="">All Classes</option>
                      <option value="D00">D00 — Longitudinal Crack</option>
                      <option value="D10">D10 — Transverse Crack</option>
                      <option value="D20">D20 — Alligator Crack</option>
                      <option value="D40">D40 — Pothole</option>
                    </select>
                  </label>
                </div>
              </div>

              <div className="card">
                {inspections.length === 0 ? (
                  <div className="empty-state">No matching inspection records found.</div>
                ) : (
                  <div className="table-wrap">
                    <table>
                      <thead>
                        <tr>
                          <th>ID</th>
                          <th>Filename</th>
                          <th>Location</th>
                          <th>Detections</th>
                          <th>Priority</th>
                          <th>Status</th>
                          <th>Timestamp</th>
                          <th>Actions</th>
                        </tr>
                      </thead>
                      <tbody>
                        {inspections.map((rec) => (
                          <tr key={rec.id}>
                            <td className="mono">#{rec.id}</td>
                            <td>{rec.original_filename}</td>
                            <td>{rec.location_name || "—"}</td>
                            <td className="mono">{rec.total_detections}</td>
                            <td>
                              <span className={priorityBadgeClass(rec.priority_label)}>
                                {rec.priority_label}
                              </span>
                            </td>
                            <td>{rec.status}</td>
                            <td>{formatDate(rec.created_at)}</td>
                            <td style={{ display: "flex", gap: 8 }}>
                              <button
                                type="button"
                                className="btn btn-secondary"
                                style={{ padding: "5px 10px", fontSize: "0.78rem" }}
                                onClick={() => openInspectionDetail(rec)}
                              >
                                Details
                              </button>
                              <button
                                type="button"
                                className="btn btn-danger"
                                style={{ padding: "5px 10px", fontSize: "0.78rem" }}
                                onClick={() => void handleDeleteInspection(rec.id)}
                              >
                                <Trash2 size={14} />
                              </button>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>

              {selectedRecord && (
                <div className="card two-col">
                  <div>
                    <div className="card-header">
                      <h2 className="card-title">Inspection #{selectedRecord.id}</h2>
                      <span className={priorityBadgeClass(selectedRecord.priority_label)}>
                        {selectedRecord.priority_label}
                      </span>
                    </div>
                    <div className="preview-frame">
                      <img
                        src={selectedRecord.annotated_image_url}
                        alt={selectedRecord.original_filename}
                      />
                    </div>
                  </div>
                  <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
                    <label className="field">
                      Review Status
                      <select
                        className="select"
                        value={statusDraft}
                        onChange={(e) => setStatusDraft(e.target.value)}
                      >
                        <option value="pending">pending</option>
                        <option value="reviewed">reviewed</option>
                        <option value="archived">archived</option>
                      </select>
                    </label>
                    <label className="field">
                      Inspector Notes
                      <textarea
                        className="textarea"
                        rows={4}
                        value={notesDraft}
                        onChange={(e) => setNotesDraft(e.target.value)}
                        placeholder="Add field verification notes..."
                      />
                    </label>
                    <div style={{ display: "flex", gap: 10 }}>
                      <button
                        type="button"
                        className="btn btn-primary"
                        disabled={savingRecord}
                        onClick={() => void handleSaveInspectionUpdate()}
                      >
                        {savingRecord ? "Saving..." : "Save Review Update"}
                      </button>
                      <button
                        type="button"
                        className="btn btn-secondary"
                        onClick={() => setSelectedRecord(null)}
                      >
                        Close
                      </button>
                    </div>
                  </div>
                </div>
              )}
            </>
          )}

          {activeTab === "model" && (
            <section className="two-col">
              <div className="card">
                <div className="card-header">
                  <h2 className="card-title">Model Availability &amp; Runtime</h2>
                  <span className={`badge ${modelStatus?.model_available ? "badge-ok" : "badge-urgent"}`}>
                    {modelStatus?.model_available ? (
                      <>
                        <CheckCircle2 size={14} /> Ready
                      </>
                    ) : (
                      <>
                        <AlertTriangle size={14} /> Checkpoint Missing
                      </>
                    )}
                  </span>
                </div>

                <div className="chart-bars">
                  <div className="status-row">
                    <span style={{ color: "var(--text-secondary)" }}>Architecture</span>
                    <span className="mono">{modelStatus?.architecture ?? "—"}</span>
                  </div>
                  <div className="status-row">
                    <span style={{ color: "var(--text-secondary)" }}>Model Version</span>
                    <span className="mono">{modelStatus?.model_version ?? "Not Loaded"}</span>
                  </div>
                  <div className="status-row">
                    <span style={{ color: "var(--text-secondary)" }}>Active Device</span>
                    <span className="mono">{modelStatus?.device ?? "CPU"}</span>
                  </div>
                  <div className="status-row">
                    <span style={{ color: "var(--text-secondary)" }}>Checkpoint Size</span>
                    <span className="mono">{formatBytes(modelStatus?.checkpoint_bytes ?? null)}</span>
                  </div>
                  <div className="status-row">
                    <span style={{ color: "var(--text-secondary)" }}>Parameters</span>
                    <span className="mono">
                      {modelStatus?.parameter_count != null
                        ? modelStatus.parameter_count.toLocaleString()
                        : "—"}
                    </span>
                  </div>
                  <div className="status-row">
                    <span style={{ color: "var(--text-secondary)" }}>SQLite Persistence</span>
                    <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
                      <Database size={14} />
                      {health?.database_connected ? "Healthy" : "Disconnected"}
                    </span>
                  </div>
                </div>

                {!modelStatus?.model_available && (
                  <div className="banner" style={{ marginTop: 18 }}>
                    <AlertTriangle size={18} style={{ flexShrink: 0 }} />
                    <div>
                      <strong>How to Enable Real Inference:</strong>
                      <ol style={{ margin: "6px 0 0 18px", padding: 0 }}>
                        <li>
                          Place a RoadSense-trained YOLOv8 checkpoint (4 classes:{" "}
                          <code>D00</code>, <code>D10</code>, <code>D20</code>, <code>D40</code>) at{" "}
                          <code>runs/grouped_split/weights/best.pt</code> or{" "}
                          <code>models/roadsense_best.pt</code>.
                        </li>
                        <li>
                          Or set <code>ROADSENSE_WEIGHTS</code> in <code>.env</code> and restart the
                          backend.
                        </li>
                      </ol>
                    </div>
                  </div>
                )}
              </div>

              <div className="card">
                <div className="card-header">
                  <h2 className="card-title">Required RoadSense Damage Classes</h2>
                  <span className="badge badge-none">4 Classes</span>
                </div>
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>Code</th>
                        <th>Description</th>
                        <th>Priority Weight</th>
                      </tr>
                    </thead>
                    <tbody>
                      {[
                        { code: "D00", desc: "Longitudinal Crack", weight: "1.0×" },
                        { code: "D10", desc: "Transverse Crack", weight: "1.2×" },
                        { code: "D20", desc: "Alligator Crack", weight: "2.0×" },
                        { code: "D40", desc: "Pothole", weight: "3.0×" },
                      ].map((row) => (
                        <tr key={row.code}>
                          <td className="mono">
                            <strong style={{ color: CLASS_META[row.code]?.color }}>{row.code}</strong>
                          </td>
                          <td>{row.desc}</td>
                          <td className="mono">{row.weight}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </section>
          )}
        </main>
      </div>
    </div>
  );
}
