import axios from "axios";

const rawBase = (import.meta.env.VITE_API_BASE_URL || "/api").replace(/\/+$/, "");

const normalizedBase = rawBase.endsWith("/api/v1")
  ? rawBase.slice(0, -3)
  : rawBase.endsWith("/api")
  ? rawBase
  : `${rawBase}/api`;

const API_BASE = normalizedBase;
const API_V1_BASE = `${API_BASE}/v1`;

// In-memory access token store (never store user DB or passwords in localStorage)
let _accessToken = null;
let _onAuthFailure = null;
let _refreshPromise = null;

export function setAccessToken(token) {
  _accessToken = token || null;
}

export function getAccessToken() {
  return _accessToken;
}

export function setAuthFailureHandler(fn) {
  _onAuthFailure = fn;
}

function getCookieValue(name) {
  if (typeof document === "undefined") return "";
  const match = document.cookie.match(new RegExp(`(?:^|; )${name}=([^;]*)`));
  return match ? decodeURIComponent(match[1]) : "";
}

const api = axios.create({
  baseURL: API_BASE,
  timeout: 15000,
  withCredentials: true,
});

const apiV1 = axios.create({
  baseURL: API_V1_BASE,
  timeout: 30000,
  withCredentials: true,
});

function attachRequestInterceptors(instance) {
  instance.interceptors.request.use((config) => {
    if (_accessToken) {
      config.headers = config.headers || {};
      config.headers.Authorization = `Bearer ${_accessToken}`;
    }
    const method = (config.method || "get").toUpperCase();
    if (["POST", "PUT", "PATCH", "DELETE"].includes(method)) {
      const csrf = getCookieValue("neuroassist_csrf_token");
      if (csrf) {
        config.headers = config.headers || {};
        config.headers["X-CSRF-Token"] = csrf;
      }
    }
    return config;
  });
}

async function performTokenRefresh() {
  if (!_refreshPromise) {
    const csrf = getCookieValue("neuroassist_csrf_token");
    _refreshPromise = axios
      .post(
        `${API_V1_BASE}/auth/refresh`,
        {},
        {
          withCredentials: true,
          headers: csrf ? { "X-CSRF-Token": csrf } : {},
        }
      )
      .then((res) => {
        const token = res.data?.access_token;
        setAccessToken(token);
        return res.data;
      })
      .finally(() => {
        _refreshPromise = null;
      });
  }
  return _refreshPromise;
}

function attachResponseInterceptors(instance) {
  instance.interceptors.response.use(
    (res) => res,
    async (error) => {
      const original = error?.config;
      const status = error?.response?.status;
      const code = error?.response?.data?.error?.code;
      const isAuthEndpoint =
        original?.url?.includes("/auth/login") ||
        original?.url?.includes("/auth/refresh") ||
        original?.url?.includes("/auth/signup") ||
        original?.url?.includes("/auth/logout");

      if (
        status === 401 &&
        code === "token_expired" &&
        original &&
        !original._retry &&
        !isAuthEndpoint
      ) {
        original._retry = true;
        try {
          await performTokenRefresh();
          original.headers = original.headers || {};
          original.headers.Authorization = `Bearer ${_accessToken}`;
          return instance(original);
        } catch {
          setAccessToken(null);
          if (_onAuthFailure) _onAuthFailure();
        }
      }
      return Promise.reject(error);
    }
  );
}

attachRequestInterceptors(api);
attachRequestInterceptors(apiV1);
attachResponseInterceptors(api);
attachResponseInterceptors(apiV1);

export function formatApiError(err, fallback = "Unable to reach the backend API.") {
  const data = err?.response?.data;
  if (data?.error?.details?.errors?.length) {
    const first = data.error.details.errors[0];
    if (first?.msg) return first.msg;
  }
  if (data?.error?.message) return data.error.message;
  if (typeof data?.detail === "string") return data.detail;
  if (err?.response?.status === 500 && !data) {
    return "Cannot reach the FastAPI backend on http://127.0.0.1:8000. Make sure the backend server is running and finished starting up.";
  }
  return err?.message || fallback;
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
  }
}

export async function getScanById(id) {
  try {
    const res = await api.get(`/scans/${encodeURIComponent(id)}`);
    return res.data;
  } catch (err) {
    throw new Error(formatApiError(err, `Failed to load scan '${id}'.`));
  }
}

export async function analyzeImage(imageId, patientId = null) {
  try {
    const body = {
      image_id: imageId,
      include_heatmap: true,
      include_summary: true,
      include_evaluation: true,
    };
    if (patientId !== null && patientId !== undefined && patientId !== "") {
      body.patient_id = Number(patientId);
    }
    const res = await apiV1.post("/analyze", body);
    return res.data;
  } catch (err) {
    throw new Error(formatApiError(err, `Failed to analyze image '${imageId}'.`));
  }
}

export async function updateScanReview(id, payload) {
  try {
    const res = await api.patch(`/scans/${encodeURIComponent(id)}/review`, payload);
    return res.data;
  } catch (err) {
    throw new Error(formatApiError(err, "Failed to save radiologist review."));
  }
}

export async function getEvaluationMetrics() {
  try {
    const res = await api.get("/evaluation");
    return res.data;
  } catch (err) {
    throw new Error(formatApiError(err, "Failed to load evaluation metrics."));
  }
}

export async function getDatasetStatistics() {
  try {
    const res = await apiV1.get("/dataset/statistics");
    return res.data;
  } catch (err) {
    throw new Error(formatApiError(err, "Failed to load dataset statistics."));
  }
}

export { API_BASE, API_V1_BASE, apiV1 };
export default api;
