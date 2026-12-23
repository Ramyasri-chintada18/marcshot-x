import { apiV1, formatApiError, setAccessToken } from "./api";

// Auth
export async function signup(payload) {
  try {
    const res = await apiV1.post("/auth/signup", payload);
    return res.data;
  } catch (err) {
    throw new Error(formatApiError(err, "Registration failed."));
  }
}

export async function login(payload) {
  try {
    const res = await apiV1.post("/auth/login", payload);
    if (res.data?.access_token) {
      setAccessToken(res.data.access_token);
    }
    return res.data;
  } catch (err) {
    throw new Error(formatApiError(err, "Login failed."));
  }
}

export async function refreshSession() {
  try {
    const res = await apiV1.post("/auth/refresh", {});
    if (res.data?.access_token) {
      setAccessToken(res.data.access_token);
    }
    return res.data;
  } catch (err) {
    setAccessToken(null);
    throw err;
  }
}

export async function logout() {
  try {
    await apiV1.post("/auth/logout", {});
  } finally {
    setAccessToken(null);
  }
}

export async function getCurrentUser() {
  try {
    const res = await apiV1.get("/auth/me");
    return res.data?.user || null;
  } catch (err) {
    throw new Error(formatApiError(err, "Failed to load user profile."));
  }
}

export async function switchHospital(hospitalId) {
  try {
    const res = await apiV1.post("/auth/switch-hospital", {
      hospital_id: hospitalId === "" || hospitalId === null ? null : Number(hospitalId),
    });
    if (res.data?.access_token) {
      setAccessToken(res.data.access_token);
    }
    return res.data;
  } catch (err) {
    throw new Error(formatApiError(err, "Failed to switch hospital."));
  }
}

export async function forgotPassword(email) {
  try {
    const res = await apiV1.post("/auth/forgot-password", { email });
    return res.data;
  } catch (err) {
    throw new Error(formatApiError(err, "Failed to request password reset."));
  }
}

export async function resetPassword(payload) {
  try {
    const res = await apiV1.post("/auth/reset-password", payload);
    return res.data;
  } catch (err) {
    throw new Error(formatApiError(err, "Failed to reset password."));
  }
}

// Doctor
export async function getDoctorProfile() {
  const res = await apiV1.get("/doctors/me");
  return res.data?.user;
}

export async function updateDoctorProfile(payload) {
  const res = await apiV1.put("/doctors/me", payload);
  return res.data;
}

export async function getDoctorPatients() {
  const res = await apiV1.get("/doctors/patients");
  return res.data;
}

export async function requestDoctorAffiliation(hospitalId) {
  try {
    const res = await apiV1.post("/doctors/request-affiliation", {
      hospital_id: Number(hospitalId),
    });
    return res.data;
  } catch (err) {
    throw new Error(formatApiError(err, "Failed to request affiliation."));
  }
}

// Patient
export async function getPatientProfile() {
  const res = await apiV1.get("/patients/me");
  return res.data?.user;
}

export async function updatePatientProfile(payload) {
  try {
    const res = await apiV1.put("/patients/me", payload);
    return res.data;
  } catch (err) {
    throw new Error(formatApiError(err, "Failed to update profile."));
  }
}

export async function getPatientReports(hospitalId = null) {
  const params = hospitalId ? { hospital_id: hospitalId } : {};
  const res = await apiV1.get("/patients/reports", { params });
  return res.data;
}

export async function downloadPatientReport(analysisId) {
  const res = await apiV1.get(`/patients/reports/${encodeURIComponent(analysisId)}/download`, {
    responseType: "blob",
  });
  const url = window.URL.createObjectURL(new Blob([res.data]));
  const link = document.createElement("a");
  link.href = url;
  link.setAttribute("download", `NeuroAssist_Report_${analysisId}.json`);
  document.body.appendChild(link);
  link.click();
  link.remove();
  window.URL.revokeObjectURL(url);
}

export async function getPatientHospitals() {
  const res = await apiV1.get("/patients/hospitals");
  return res.data;
}

export async function getPatientConsents() {
  const res = await apiV1.get("/patients/consents");
  return res.data;
}

export async function grantPatientConsent(payload) {
  try {
    const res = await apiV1.post("/patients/consents", payload);
    return res.data;
  } catch (err) {
    throw new Error(formatApiError(err, "Failed to grant consent."));
  }
}

export async function revokePatientConsent(consentId) {
  try {
    const res = await apiV1.delete(`/patients/consents/${consentId}`);
    return res.data;
  } catch (err) {
    throw new Error(formatApiError(err, "Failed to revoke consent."));
  }
}

export async function getPatientUploads() {
  const res = await apiV1.get("/patients/uploads");
  return res.data;
}

export async function uploadPatientFile({ file, uploadType, title, notes, hospitalId }) {
  try {
    const formData = new FormData();
    formData.append("file", file);
    formData.append("upload_type", uploadType || "mri_scan");
    formData.append("title", title || "");
    formData.append("notes", notes || "");
    if (hospitalId) {
      formData.append("hospital_id", String(hospitalId));
    }
    const res = await apiV1.post("/patients/uploads", formData, {
      headers: { "Content-Type": "multipart/form-data" },
    });
    return res.data;
  } catch (err) {
    throw new Error(formatApiError(err, "Failed to upload file."));
  }
}

export async function sendPatientUploadForReview(uploadId, hospitalId = null) {
  try {
    const res = await apiV1.post(`/patients/uploads/${uploadId}/send-for-review`, {
      hospital_id: hospitalId ? Number(hospitalId) : null,
    });
    return res.data;
  } catch (err) {
    throw new Error(formatApiError(err, "Failed to send scan to doctor for review."));
  }
}

export async function downloadPatientUpload(uploadId, filename = "document") {
  const res = await apiV1.get(`/patients/uploads/${uploadId}/file`, {
    responseType: "blob",
  });
  const url = window.URL.createObjectURL(new Blob([res.data]));
  const link = document.createElement("a");
  link.href = url;
  link.setAttribute("download", filename);
  document.body.appendChild(link);
  link.click();
  link.remove();
  window.URL.revokeObjectURL(url);
}

export async function deletePatientUpload(uploadId) {
  try {
    const res = await apiV1.delete(`/patients/uploads/${uploadId}`);
    return res.data;
  } catch (err) {
    throw new Error(formatApiError(err, "Failed to delete upload."));
  }
}

export async function analyzePatientUpload(uploadId) {
  try {
    const res = await apiV1.post(`/patients/uploads/${uploadId}/analyze`, {});
    return res.data;
  } catch (err) {
    throw new Error(formatApiError(err, "Failed to analyze MRI scan."));
  }
}

export async function fetchPatientUploadBlobUrl(uploadId, kind = "file") {
  const endpoint =
    kind === "heatmap"
      ? `/patients/uploads/${uploadId}/heatmap`
      : `/patients/uploads/${uploadId}/file`;
  const res = await apiV1.get(endpoint, { responseType: "blob" });
  return window.URL.createObjectURL(new Blob([res.data]));
}

// Super Admin
export async function getAdminStatistics() {
  const res = await apiV1.get("/admin/statistics");
  return res.data;
}

export async function getAdminUsers(params = {}) {
  const res = await apiV1.get("/admin/users", { params });
  return res.data;
}

export async function getAdminDoctors(params = {}) {
  const res = await apiV1.get("/admin/doctors", { params });
  return res.data;
}

export async function getAdminPatients() {
  const res = await apiV1.get("/admin/patients");
  return res.data;
}

export async function getAdminHospitals(params = {}) {
  const res = await apiV1.get("/admin/hospitals", { params });
  return res.data;
}

export async function verifyAdminDoctor(doctorId, payload) {
  try {
    const res = await apiV1.patch(`/admin/doctors/${doctorId}/verify`, payload);
    return res.data;
  } catch (err) {
    throw new Error(formatApiError(err, "Failed to update doctor verification."));
  }
}

export async function approveAdminHospital(hospitalId, payload) {
  try {
    const res = await apiV1.patch(`/admin/hospitals/${hospitalId}/approve`, payload);
    return res.data;
  } catch (err) {
    throw new Error(formatApiError(err, "Failed to update hospital status."));
  }
}

export async function updateAdminUserStatus(userId, isActive) {
  try {
    const res = await apiV1.patch(`/admin/users/${userId}/status`, {
      is_active: Boolean(isActive),
    });
    return res.data;
  } catch (err) {
    throw new Error(formatApiError(err, "Failed to update user status."));
  }
}

export async function getAdminAuditLogs(params = {}) {
  const res = await apiV1.get("/admin/audit-logs", { params });
  return res.data;
}
