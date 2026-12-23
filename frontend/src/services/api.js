import axios from "axios";

<<<<<<< Updated upstream
const API_BASE = (import.meta.env.VITE_API_BASE_URL || "/api/v1").replace(/\/$/, "");

const api = axios.create({
  baseURL: API_BASE,
  timeout: 30000,
});

const CLASS_LABEL_MAP = {
  glioma: "Glioma",
  meningioma: "Meningioma",
  notumor: "No Tumor",
  pituitary: "Pituitary",
};

const REVIEW_STATUS_LABEL = {
  pending: "Pending",
  accepted: "Approved",
  rejected: "Rejected",
  corrected: "Approved",
};

const LABEL_TO_REVIEW_STATUS = {
  Pending: "pending",
  Approved: "accepted",
  Rejected: "rejected",
};

function formatClassName(raw) {
  if (!raw) return "Awaiting Analysis";
  const key = String(raw).toLowerCase().replace(/\s+/g, "");
  return CLASS_LABEL_MAP[key] || String(raw);
}

function mapAnalysisScores(classScores = {}) {
  const ordered = ["glioma", "meningioma", "notumor", "pituitary"];
  return ordered.map((k) => ({
    label: CLASS_LABEL_MAP[k],
    value: Number(((classScores[k] ?? 0) * 100).toFixed(1)),
  }));
}

function mapImageWithAnalysis(img, analysis = null) {
  const hasAnalysis = Boolean(analysis);
  const predClass = hasAnalysis ? formatClassName(analysis.predicted_class) : "Awaiting Analysis";
  const confidence = hasAnalysis ? Number(analysis.prediction_score ?? 0) : 0;
  const uncertainty = hasAnalysis ? Number(Math.max(0, 1 - confidence).toFixed(4)) : 0;
  const status = hasAnalysis
    ? REVIEW_STATUS_LABEL[analysis.review_status] || "Pending"
    : "Pending";

  return {
    id: img.image_id,
    analysisId: analysis?.analysis_id || null,
    patientId: img.dataset_split ? `${img.dataset_split.toUpperCase()} SPLIT` : "N/A",
    patientName: img.filename || img.image_id,
    modality: "Brain MRI (2D)",
    date: (analysis?.created_at || img.created_at || "").slice(0, 10) || "—",
    predictedClass: predClass,
    confidence,
    uncertainty,
    tumorScore: hasAnalysis ? Number(analysis.tumor_score ?? 0) : 0,
    flagged: hasAnalysis ? Boolean(analysis.flagged) : false,
    status,
    probabilities: hasAnalysis ? mapAnalysisScores(analysis.class_scores) : [],
    imageUrl: img.file_url || `${API_BASE}/images/${img.image_id}/file`,
    heatmapUrl: analysis?.heatmap_url || null,
    aiSummary:
      analysis?.ai_summary ||
      "No AI summary generated yet. Model weights are generated upon training completion; run analysis once brain_mri_model.pth is loaded.",
    radiologistNotes: analysis?.radiologist_notes || "",
    factualCheckScore: analysis?.factual_check_score ?? null,
    datasetSplit: img.dataset_split || "unspecified",
    hasAnalysis,
    isMock: Boolean(analysis?.mock),
  };
}

export async function getBackendHealth() {
  const res = await api.get("/health");
  return res.data;
}

export async function getDatasetStatistics() {
  const res = await api.get("/dataset/statistics");
  return res.data;
}

export async function getScans(pageSize = 24, datasetSplit = "validation") {
  const params = { page: 1, page_size: pageSize };
  if (datasetSplit) params.dataset_split = datasetSplit;

  const [imagesRes, analysesRes] = await Promise.all([
    api.get("/images", { params }),
    api.get("/analyses", { params: { page: 1, page_size: 100, include_mock: true } }).catch(() => ({ data: { items: [] } })),
  ]);

  const images = imagesRes.data?.items || [];
  const analyses = analysesRes.data?.items || [];
  const latestByImage = new Map();
  for (const a of analyses) {
    if (!latestByImage.has(a.image_id)) {
      latestByImage.set(a.image_id, a);
    }
=======
const rawBase = (
  import.meta.env.VITE_API_BASE_URL || "http://localhost:8000/api"
).replace(/\/+$/, "");

// Support either "http://localhost:8000" or "http://localhost:8000/api"
const API_BASE = rawBase.endsWith("/api") ? rawBase : `${rawBase}/api`;
const API_V1_BASE = `${API_BASE}/v1`;

const api = axios.create({
  baseURL: API_BASE,
  timeout: 15000,
});

const apiV1 = axios.create({
  baseURL: API_V1_BASE,
  timeout: 30000,
});

function formatApiError(err, fallback = "Unable to reach the backend API.") {
  const detail =
    err?.response?.data?.error?.message ||
    err?.response?.data?.detail ||
    err?.message;
  return detail || fallback;
}

export async function getHealth() {
  try {
    const res = await apiV1.get("/health");
    return res.data;
  } catch (err) {
    throw new Error(formatApiError(err, "Backend health check failed."));
  }
}

export async function getScans() {
  try {
    const res = await api.get("/scans");
    return Array.isArray(res.data) ? res.data : [];
  } catch (err) {
    throw new Error(formatApiError(err, "Failed to load MRI scans from backend."));
>>>>>>> Stashed changes
  }
  return images.map((img) => mapImageWithAnalysis(img, latestByImage.get(img.image_id) || null));
}

export async function getScanById(id) {
<<<<<<< Updated upstream
  const imgRes = await api.get(`/images/${encodeURIComponent(id)}`);
  const analysesRes = await api
    .get("/analyses", { params: { image_id: id, page: 1, page_size: 1, include_mock: true } })
    .catch(() => ({ data: { items: [] } }));
  const analysis = analysesRes.data?.items?.[0] || null;
  if (!analysis) {
    return mapImageWithAnalysis(imgRes.data, null);
=======
  try {
    const res = await api.get(`/scans/${encodeURIComponent(id)}`);
    return res.data;
  } catch (err) {
    throw new Error(formatApiError(err, `Failed to load scan '${id}'.`));
  }
}

export async function analyzeImage(imageId) {
  try {
    const res = await apiV1.post("/analyze", {
      image_id: imageId,
      include_heatmap: true,
      include_summary: true,
      include_evaluation: true,
    });
    return res.data;
  } catch (err) {
    throw new Error(formatApiError(err, `Failed to analyze image '${imageId}'.`));
>>>>>>> Stashed changes
  }
  const detailRes = await api.get(`/analyses/${encodeURIComponent(analysis.analysis_id)}`).catch(() => null);
  const detail = detailRes?.data;
  const enriched = {
    ...analysis,
    ai_summary: detail?.summary?.generated_summary || null,
    radiologist_notes: detail?.reviews?.[0]?.reviewer_comments || "",
    factual_check_score: detail?.evaluation ? Number((detail.evaluation.total_score / (detail.evaluation.max_score || 25)).toFixed(2)) : null,
  };
  return mapImageWithAnalysis(imgRes.data, enriched);
}

export async function runAnalyzeImage(imageId) {
  const res = await api.post("/analyze", {
    image_id: imageId,
    include_heatmap: true,
    include_summary: true,
    include_evaluation: true,
  });
  return res.data;
}

export async function updateScanReview(id, payload) {
<<<<<<< Updated upstream
  const targetScan = await getScanById(id);
  if (!targetScan.analysisId) {
    throw new Error("Run model analysis on this scan before submitting a review.");
=======
  try {
    const res = await api.patch(`/scans/${encodeURIComponent(id)}/review`, payload);
    return res.data;
  } catch (err) {
    throw new Error(formatApiError(err, "Failed to save radiologist review."));
>>>>>>> Stashed changes
  }
  const backendStatus = LABEL_TO_REVIEW_STATUS[payload.status] || "pending";
  const res = await api.post("/reviews", {
    analysis_id: targetScan.analysisId,
    review_status: backendStatus === "pending" ? "corrected" : backendStatus,
    corrected_summary: payload.aiSummary || undefined,
    reviewer_comments: payload.radiologistNotes || undefined,
  });
  return {
    id,
    ...payload,
    updatedAt: res.data?.reviewed_at || new Date().toISOString(),
    reviewId: res.data?.review_id,
  };
}

export async function getEvaluationMetrics() {
<<<<<<< Updated upstream
  const [modelRes, sumRes] = await Promise.all([
    api.get("/evaluation/model").catch(() => ({ data: { available: false } })),
    api.get("/evaluation/summaries", { params: { include_mock: false } }).catch(() => ({ data: { available: false } })),
  ]);

  const modelData = modelRes.data || {};
  const cls = modelData.classification_metrics || {};
  const flag = modelData.flagging_metrics || {};
  const avg = sumRes.data?.average_scores || {};

  const pct = (v) => (typeof v === "number" ? Number((v <= 1 ? v * 100 : v).toFixed(1)) : 0);

  const perClassObj = cls.per_class || {};
  const perClass = Object.entries(perClassObj).map(([k, stats]) => ({
    label: formatClassName(k),
    precision: pct(stats?.precision ?? 0),
    recall: pct(stats?.recall ?? 0),
    f1: pct(stats?.f1 ?? stats?.["f1-score"] ?? 0),
  }));

  return {
    available: Boolean(modelData.available),
    modelMetrics: [
      { name: "Accuracy", value: pct(cls.accuracy ?? 0) },
      { name: "Macro F1", value: pct(cls.macro_f1 ?? 0) },
      { name: "Sensitivity", value: pct(flag.sensitivity ?? 0) },
      { name: "Specificity", value: pct(flag.specificity ?? 0) },
    ],
    perClass,
    summaryQuality: [
      { metric: "Accuracy", score: pct((avg.accuracy ?? 0) / 5) },
      { metric: "Completeness", score: pct((avg.completeness ?? 0) / 5) },
      { metric: "No Hallucinations", score: pct((avg.no_invented_findings ?? 0) / 5) },
      { metric: "Clarity", score: pct((avg.clarity ?? 0) / 5) },
      { metric: "Cautious Wording", score: pct((avg.cautious_wording ?? 0) / 5) },
    ],
    raw: { model: modelData, summaries: sumRes.data || {} },
  };
=======
  try {
    const res = await api.get("/evaluation");
    return res.data;
  } catch (err) {
    throw new Error(formatApiError(err, "Failed to load evaluation metrics."));
  }
>>>>>>> Stashed changes
}

export async function getDatasetStatistics() {
  try {
    const res = await apiV1.get("/dataset/statistics");
    return res.data;
  } catch (err) {
    throw new Error(formatApiError(err, "Failed to load dataset statistics."));
  }
}

export { API_BASE, API_V1_BASE };
export default api;
