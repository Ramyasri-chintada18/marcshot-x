import axios from "axios";
import { mockScans, mockEvaluation } from "./mockData";

const api = axios.create({
  baseURL: import.meta.env.VITE_API_BASE_URL || "http://localhost:8000/api",
  timeout: 8000,
});

export async function getScans() {
  try {
    const res = await api.get("/scans");
    return res.data;
  } catch {
    return mockScans;
  }
}

export async function getScanById(id) {
  try {
    const res = await api.get(`/scans/${id}`);
    return res.data;
  } catch {
    return mockScans.find((s) => s.id === id) || null;
  }
}

export async function updateScanReview(id, payload) {
  try {
    const res = await api.patch(`/scans/${id}/review`, payload);
    return res.data;
  } catch {
    return { id, ...payload, updatedAt: new Date().toISOString() };
  }
}

export async function getEvaluationMetrics() {
  try {
    const res = await api.get("/evaluation");
    return res.data;
  } catch {
    return mockEvaluation;
  }
}

export default api;
