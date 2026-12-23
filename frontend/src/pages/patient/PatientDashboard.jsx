import { useCallback, useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import {
  AlertCircle,
  AlertTriangle,
  BrainCircuit,
  CheckCircle2,
  Clock,
  Download,
  FileText,
  Layers,
  ShieldCheck,
  Sparkles,
  Trash2,
  Upload,
} from "lucide-react";
import PatientSidebar from "../../components/layout/PatientSidebar";
import { useAuth } from "../../context/AuthContext";
import {
  analyzePatientUpload,
  deletePatientUpload,
  downloadPatientReport,
  downloadPatientUpload,
  fetchPatientUploadBlobUrl,
  getPatientConsents,
  getPatientHospitals,
  getPatientReports,
  getPatientUploads,
  grantPatientConsent,
  revokePatientConsent,
  sendPatientUploadForReview,
  updatePatientProfile,
  uploadPatientFile,
} from "../../services/authService";

const CLASS_DISPLAY = {
  glioma: "Glioma",
  meningioma: "Meningioma",
  pituitary: "Pituitary",
  notumor: "No Tumor",
};

function formatFileSize(bytes) {
  if (!bytes || bytes < 1024) return `${bytes || 0} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function PatientUploadCard({
  upload,
  hospitals = [],
  onAnalyze,
  onSendForReview,
  onDelete,
  analyzingId,
  sendingId,
}) {
  const [imageUrl, setImageUrl] = useState(null);
  const [heatmapUrl, setHeatmapUrl] = useState(null);
  const [showHeatmap, setShowHeatmap] = useState(false);
  const [targetHospitalId, setTargetHospitalId] = useState(
    upload.sent_to_hospital_id ? String(upload.sent_to_hospital_id) : ""
  );

  const isImage =
    upload.upload_type === "mri_scan" &&
    /\.(png|jpe?g|webp)$/i.test(upload.original_filename || "");

  useEffect(() => {
    let active = true;
    let objImg = null;
    let objHeat = null;

    if (isImage) {
      fetchPatientUploadBlobUrl(upload.id, "file")
        .then((url) => {
          objImg = url;
          if (active) setImageUrl(url);
        })
        .catch(() => {});
    }
    if (upload.heatmap_url) {
      fetchPatientUploadBlobUrl(upload.id, "heatmap")
        .then((url) => {
          objHeat = url;
          if (active) setHeatmapUrl(url);
        })
        .catch(() => {});
    }

    return () => {
      active = false;
      if (objImg) window.URL.revokeObjectURL(objImg);
      if (objHeat) window.URL.revokeObjectURL(objHeat);
    };
  }, [upload.id, upload.heatmap_url, isImage]);

  const classScores = upload.class_scores || {};
  const scoreEntries = Object.entries(classScores);
  const predDisplay =
    CLASS_DISPLAY[String(upload.predicted_class || "").toLowerCase()] ||
    upload.predicted_class;

  return (
    <div className="bg-white border border-slate-200 rounded-2xl p-5 shadow-sm space-y-4">
      {/* Header */}
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="flex items-start gap-3 min-w-0">
          <FileText className="w-5 h-5 text-teal-600 shrink-0 mt-0.5" />
          <div className="min-w-0">
            <h4 className="text-base font-bold text-[#0f2942] truncate">
              {upload.title}
            </h4>
            <p className="text-xs text-slate-500 truncate">
              {upload.original_filename} · {formatFileSize(upload.size_bytes)} · Uploaded{" "}
              {upload.uploaded_at?.slice(0, 10) || "—"}
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {upload.is_mock && upload.analysis_status === "completed" && (
            <span className="px-2.5 py-0.5 rounded-full bg-indigo-100 text-indigo-800 text-[11px] font-semibold">
              DEMO / MOCK AI
            </span>
          )}
          {upload.analysis_status === "completed" && upload.flagged && (
            <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full bg-amber-100 text-amber-800 text-[11px] font-semibold">
              <AlertTriangle className="w-3 h-3" /> Flagged for Review
            </span>
          )}
          {upload.analysis_status === "completed" && !upload.flagged && (
            <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full bg-emerald-100 text-emerald-800 text-[11px] font-semibold">
              <CheckCircle2 className="w-3 h-3" /> Analyzed
            </span>
          )}
          <span
            className={`px-2.5 py-0.5 rounded-full text-[11px] font-medium ${
              upload.upload_type === "mri_scan"
                ? "bg-sky-100 text-sky-800"
                : "bg-slate-100 text-slate-700"
            }`}
          >
            {upload.upload_type === "mri_scan" ? "MRI Scan" : "Past Report"}
          </span>
        </div>
      </div>

      {/* Content Grid: Image + AI Text Finding */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        {isImage && (
          <div className="space-y-2">
            <div className="bg-slate-950 rounded-xl overflow-hidden h-56 flex items-center justify-center">
              {showHeatmap && heatmapUrl ? (
                <img
                  src={heatmapUrl}
                  alt="Grad-CAM Attention Heatmap"
                  className="max-h-full max-w-full object-contain"
                />
              ) : imageUrl ? (
                <img
                  src={imageUrl}
                  alt={upload.title}
                  className="max-h-full max-w-full object-contain"
                />
              ) : (
                <span className="text-xs text-slate-400">Loading scan preview...</span>
              )}
            </div>
            {heatmapUrl && (
              <button
                type="button"
                onClick={() => setShowHeatmap((prev) => !prev)}
                className="w-full inline-flex items-center justify-center gap-1.5 px-3 py-1.5 rounded-lg border border-slate-200 bg-slate-50 hover:bg-slate-100 text-xs font-medium text-slate-700"
              >
                <Layers className="w-3.5 h-3.5 text-teal-600" />
                {showHeatmap ? "Show Original MRI" : "Show AI Attention Heatmap"}
              </button>
            )}
          </div>
        )}

        <div className={isImage ? "lg:col-span-2 space-y-3" : "lg:col-span-3 space-y-3"}>
          {/* AI Preliminary Text Summary */}
          <div className="rounded-xl bg-[#f0f7ff] border border-sky-200 p-4 space-y-2">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <p className="text-xs font-bold uppercase tracking-wider text-[#0f2942] flex items-center gap-1.5">
                <Sparkles className="w-3.5 h-3.5 text-teal-600" />
                AI Analysis Finding (Text Format)
              </p>
              {upload.analysis_status === "completed" && predDisplay && (
                <span className="text-xs font-semibold text-teal-800">
                  Detected: {predDisplay} ({((upload.confidence_score || 0) * 100).toFixed(1)}%)
                </span>
              )}
            </div>

            {upload.ai_summary ? (
              <p className="text-sm text-slate-800 whitespace-pre-line leading-relaxed">
                {upload.ai_summary}
              </p>
            ) : (
              <p className="text-xs text-slate-600">
                No AI text summary generated yet. Click{" "}
                <strong>Analyze with AI</strong> below to inspect this MRI scan.
              </p>
            )}
          </div>

          {/* Class Probability Breakdown */}
          {scoreEntries.length > 0 && (
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
              {scoreEntries.map(([key, val]) => {
                const pct = Math.round(Number(val) * 1000) / 10;
                const isTop =
                  String(key).toLowerCase() ===
                  String(upload.predicted_class || "").toLowerCase();
                return (
                  <div
                    key={key}
                    className={`rounded-lg border p-2 text-xs ${
                      isTop
                        ? "border-teal-400 bg-teal-50/70"
                        : "border-slate-200 bg-slate-50"
                    }`}
                  >
                    <p className="text-slate-600 font-medium">
                      {CLASS_DISPLAY[String(key).toLowerCase()] || key}
                    </p>
                    <p className="text-sm font-bold text-[#0f2942] mt-0.5">{pct}%</p>
                    <div className="mt-1 h-1.5 rounded-full bg-slate-200 overflow-hidden">
                      <div
                        className={`h-full rounded-full ${isTop ? "bg-teal-600" : "bg-slate-400"}`}
                        style={{ width: `${Math.min(100, pct)}%` }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          )}

          {upload.notes && (
            <p className="text-xs text-slate-600">
              <strong>Your Notes:</strong> {upload.notes}
            </p>
          )}
        </div>
      </div>

      {/* Doctor Review Routing Bar */}
      {isImage && upload.analysis_status === "completed" && (
        <div className="rounded-xl bg-slate-50 border border-slate-200 px-3.5 py-2.5 flex flex-wrap items-center justify-between gap-2 text-xs">
          {upload.sent_to_hospital_name ? (
            <span className="text-slate-700">
              Sent to <strong>{upload.sent_to_hospital_name}</strong> · Doctor Review Status:{" "}
              <strong className="uppercase text-teal-700">
                {upload.review_status === "accepted" || upload.review_status === "corrected"
                  ? "Doctor Approved"
                  : upload.review_status || "Pending"}
              </strong>
            </span>
          ) : (
            <span className="text-slate-600">
              Send this MRI scan & AI finding to a verified hospital doctor for approval:
            </span>
          )}
          <div className="flex flex-wrap items-center gap-2">
            <select
              value={targetHospitalId}
              onChange={(e) => setTargetHospitalId(e.target.value)}
              aria-label="Select hospital for doctor review"
              className="rounded-lg border border-slate-300 bg-white px-2.5 py-1 text-xs"
            >
              <option value="">Choose hospital...</option>
              {hospitals.map((h) => (
                <option key={h.id} value={String(h.id)}>
                  {h.hospital_name}
                </option>
              ))}
            </select>
            <button
              type="button"
              disabled={!targetHospitalId || sendingId === upload.id}
              onClick={() => onSendForReview(upload.id, targetHospitalId)}
              className="px-3 py-1 rounded-lg bg-teal-600 hover:bg-teal-700 text-white font-medium disabled:opacity-50"
            >
              {sendingId === upload.id
                ? "Sending..."
                : upload.sent_to_hospital_id
                ? "Update Hospital"
                : "Send to Doctor"}
            </button>
          </div>
        </div>
      )}

      {/* Footer Actions */}
      <div className="flex flex-wrap items-center justify-between gap-2 pt-3 border-t border-slate-100 text-xs">
        <span className="text-[11px] text-slate-400">
          Preliminary AI output only — confirm with a certified radiologist.
        </span>
        <div className="flex flex-wrap items-center gap-2">
          {isImage && (
            <button
              onClick={() => onAnalyze(upload.id)}
              disabled={analyzingId === upload.id}
              className="inline-flex items-center gap-1 px-3 py-1.5 rounded-lg bg-[#0f2942] text-white hover:bg-[#153a5c] font-medium disabled:opacity-50"
            >
              <Sparkles className="w-3.5 h-3.5" />
              {analyzingId === upload.id
                ? "Analyzing..."
                : upload.analysis_status === "completed"
                ? "Re-run AI Analysis"
                : "Analyze with AI"}
            </button>
          )}
          <button
            onClick={() => downloadPatientUpload(upload.id, upload.original_filename)}
            className="inline-flex items-center gap-1 px-3 py-1.5 rounded-lg bg-teal-50 text-teal-700 hover:bg-teal-100 font-medium"
          >
            <Download className="w-3.5 h-3.5" /> Download
          </button>
          <button
            onClick={() => onDelete(upload.id)}
            className="inline-flex items-center gap-1 px-3 py-1.5 rounded-lg bg-rose-50 text-rose-700 hover:bg-rose-100 font-medium"
          >
            <Trash2 className="w-3.5 h-3.5" /> Delete
          </button>
        </div>
      </div>
    </div>
  );
}

export default function PatientDashboard() {
  const { user, logout, refreshProfile } = useAuth();
  const navigate = useNavigate();

  const [activeTab, setActiveTab] = useState("reports");
  const [reportFilter, setReportFilter] = useState("all");
  const [reports, setReports] = useState([]);
  const [uploads, setUploads] = useState([]);
  const [hospitals, setHospitals] = useState([]);
  const [consents, setConsents] = useState([]);
  const [consentHospitalId, setConsentHospitalId] = useState("");
  const [consentDays, setConsentDays] = useState(90);

  // Upload form state
  const [uploadFile, setUploadFile] = useState(null);
  const [uploadType, setUploadType] = useState("mri_scan");
  const [uploadTitle, setUploadTitle] = useState("");
  const [uploadNotes, setUploadNotes] = useState("");
  const [uploading, setUploading] = useState(false);
  const [analyzingId, setAnalyzingId] = useState(null);
  const [sendingId, setSendingId] = useState(null);
  const [uploadHospitalId, setUploadHospitalId] = useState(
    user?.patient?.preferred_hospital_id
      ? String(user.patient.preferred_hospital_id)
      : ""
  );

  const [profileForm, setProfileForm] = useState({
    full_name: user?.full_name || "",
    phone: user?.phone || "",
    city: user?.patient?.city || "",
    state: user?.patient?.state || "",
    gender: user?.patient?.gender || "",
  });
  const [message, setMessage] = useState("");
  const [error, setError] = useState("");

  const loadData = useCallback(async () => {
    setError("");
    try {
      const [repRes, upRes, hospRes, conRes] = await Promise.all([
        getPatientReports(),
        getPatientUploads(),
        getPatientHospitals(),
        getPatientConsents(),
      ]);
      setReports(repRes?.items || []);
      setUploads(upRes?.items || []);
      setHospitals(hospRes?.items || []);
      setConsents(conRes?.items || []);
    } catch (err) {
      setError(err.message || "Failed to load patient portal data.");
    }
  }, []);

  useEffect(() => {
    loadData();
  }, [loadData]);

  const handleFileUpload = async (e) => {
    e.preventDefault();
    if (!uploadFile) {
      setError("Please select an MRI scan image or report file to upload.");
      return;
    }
    setUploading(true);
    setError("");
    setMessage("");
    try {
      const res = await uploadPatientFile({
        file: uploadFile,
        uploadType,
        title: uploadTitle.trim(),
        notes: uploadNotes.trim(),
        hospitalId: uploadHospitalId || null,
      });
      setMessage(
        res.message || "Uploaded and analyzed! See your AI text summary in Reports."
      );
      setUploadFile(null);
      setUploadTitle("");
      setUploadNotes("");
      const inputEl = document.getElementById("patient-file-input");
      if (inputEl) inputEl.value = "";
      await loadData();
      setActiveTab("reports");
    } catch (err) {
      setError(err.message);
    } finally {
      setUploading(false);
    }
  };

  const handleAnalyzeUpload = async (id) => {
    setAnalyzingId(id);
    setError("");
    setMessage("");
    try {
      const res = await analyzePatientUpload(id);
      setMessage(res.message || "AI analysis completed.");
      await loadData();
    } catch (err) {
      setError(err.message);
    } finally {
      setAnalyzingId(null);
    }
  };

  const handleSendForReview = async (id, hospitalId) => {
    setSendingId(id);
    setError("");
    setMessage("");
    try {
      const res = await sendPatientUploadForReview(id, hospitalId);
      setMessage(res.message || "Sent to doctor dashboard for approval.");
      await loadData();
    } catch (err) {
      setError(err.message);
    } finally {
      setSendingId(null);
    }
  };

  const handleDeleteUpload = async (id) => {
    setError("");
    setMessage("");
    try {
      await deletePatientUpload(id);
      setMessage("Uploaded item removed.");
      await loadData();
    } catch (err) {
      setError(err.message);
    }
  };

  const handleGrantConsent = async (e) => {
    e.preventDefault();
    if (!consentHospitalId) return;
    setError("");
    setMessage("");
    try {
      await grantPatientConsent({
        hospital_id: Number(consentHospitalId),
        expires_in_days: Number(consentDays) || 90,
      });
      setConsentHospitalId("");
      setMessage("Consent granted successfully.");
      await loadData();
    } catch (err) {
      setError(err.message);
    }
  };

  const handleRevokeConsent = async (id) => {
    setError("");
    setMessage("");
    try {
      await revokePatientConsent(id);
      setMessage("Consent revoked.");
      await loadData();
    } catch (err) {
      setError(err.message);
    }
  };

  const handleProfileSave = async (e) => {
    e.preventDefault();
    setError("");
    setMessage("");
    try {
      await updatePatientProfile(profileForm);
      await refreshProfile();
      setMessage("Profile updated successfully.");
    } catch (err) {
      setError(err.message);
    }
  };

  const handleLogout = async () => {
    await logout();
    navigate("/login", { replace: true });
  };

  const patientId = user?.patient?.patient_id || "—";
  const showNewReports =
    reportFilter === "all" ||
    reportFilter === "approved" ||
    reportFilter === "pending";
  const filteredReports = reports.filter((r) => {
    if (reportFilter === "approved") return r.is_approved;
    if (reportFilter === "pending") return !r.is_approved;
    return true;
  });
  const showUploads = reportFilter === "all" || reportFilter === "past";

  return (
    <div className="min-h-screen flex flex-col bg-[#f4f8fc]">
      <header className="h-16 bg-white border-b border-slate-200 px-6 flex items-center justify-between sticky top-0 z-20">
        <div className="flex items-center gap-3">
          <div className="w-9 h-9 rounded-lg bg-[#0f2942] text-white flex items-center justify-center">
            <BrainCircuit className="w-5 h-5" />
          </div>
          <div>
            <h1 className="text-base font-bold text-[#0f2942] leading-tight">NeuroAssist AI</h1>
            <p className="text-xs text-slate-500">Patient Portal</p>
          </div>
        </div>
        <div className="text-right">
          <p className="text-sm font-semibold text-slate-900">{user?.full_name}</p>
          <p className="text-xs font-mono text-teal-700">{patientId}</p>
        </div>
      </header>

      <div className="flex flex-1">
        <PatientSidebar
          activeTab={activeTab}
          onSelectTab={setActiveTab}
          onLogout={handleLogout}
        />

        <main className="flex-1 p-6 space-y-5 overflow-x-hidden">
          {error && (
            <div className="rounded-xl bg-rose-50 border border-rose-200 px-4 py-2.5 text-sm text-rose-800 flex items-center gap-2">
              <AlertCircle className="w-4 h-4 shrink-0" />
              <span>{error}</span>
            </div>
          )}
          {message && (
            <div className="rounded-xl bg-emerald-50 border border-emerald-200 px-4 py-2.5 text-sm text-emerald-800 flex items-center gap-2">
              <CheckCircle2 className="w-4 h-4 shrink-0" />
              <span>{message}</span>
            </div>
          )}

          {/* REPORTS SECTION */}
          {activeTab === "reports" && (
            <div className="space-y-6">
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                <div>
                  <h2 className="text-2xl font-bold text-[#0f2942]">Reports</h2>
                  <p className="text-sm text-slate-500">
                    View AI text findings from your uploaded MRI scans, saved past reports, and
                    doctor-approved hospital reports.
                  </p>
                </div>
                <button
                  onClick={() => setActiveTab("upload")}
                  className="self-start inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-teal-600 hover:bg-teal-700 text-white text-sm font-semibold"
                >
                  <Upload className="w-4 h-4" /> Upload MRI / Report
                </button>
              </div>

              <div className="flex flex-wrap gap-2">
                {[
                  { key: "all", label: `All (${reports.length + uploads.length})` },
                  { key: "past", label: `Uploaded Scans & Past Reports (${uploads.length})` },
                  { key: "approved", label: "Doctor Approved" },
                  { key: "pending", label: "Pending Review" },
                ].map((f) => (
                  <button
                    key={f.key}
                    onClick={() => setReportFilter(f.key)}
                    className={`px-3.5 py-1.5 rounded-xl text-xs font-medium border transition-colors ${
                      reportFilter === f.key
                        ? "bg-[#0f2942] text-white border-[#0f2942]"
                        : "bg-white text-slate-600 border-slate-200 hover:bg-slate-50"
                    }`}
                  >
                    {f.label}
                  </button>
                ))}
              </div>

              {/* Uploaded MRI Scans & Past Reports WITH AI Text Findings */}
              {showUploads && (
                <div className="space-y-4">
                  <h3 className="text-sm font-semibold uppercase tracking-wider text-slate-500">
                    Uploaded MRI Scans & Past Reports (with AI Text Analysis)
                  </h3>
                  {uploads.map((u) => (
                    <PatientUploadCard
                      key={u.id}
                      upload={u}
                      hospitals={hospitals}
                      analyzingId={analyzingId}
                      sendingId={sendingId}
                      onAnalyze={handleAnalyzeUpload}
                      onSendForReview={handleSendForReview}
                      onDelete={handleDeleteUpload}
                    />
                  ))}
                  {uploads.length === 0 && (
                    <div className="bg-white border border-dashed border-slate-300 rounded-xl p-6 text-center text-sm text-slate-500">
                      No past reports or MRI scans uploaded yet. Click{" "}
                      <strong>Upload MRI / Report</strong> to upload a scan and generate a text AI
                      analysis summary.
                    </div>
                  )}
                </div>
              )}

              {/* New & Doctor-Reviewed Hospital Reports */}
              {showNewReports && (
                <div className="space-y-3">
                  <h3 className="text-sm font-semibold uppercase tracking-wider text-slate-500">
                    Hospital-Reviewed Reports
                  </h3>
                  {filteredReports.map((r) => (
                    <div
                      key={r.analysis_id}
                      className="bg-white border border-slate-200 rounded-xl p-5 shadow-sm space-y-3"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div>
                          <p className="text-sm font-bold text-[#0f2942]">{r.hospital_name}</p>
                          <p className="text-xs text-slate-500">
                            Exam Date: {r.exam_date} · Report ID: {r.analysis_id}
                          </p>
                        </div>
                        <span
                          className={`inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-semibold ${
                            r.is_approved
                              ? "bg-emerald-100 text-emerald-800"
                              : "bg-amber-100 text-amber-800"
                          }`}
                        >
                          {r.is_approved ? (
                            <CheckCircle2 className="w-3.5 h-3.5" />
                          ) : (
                            <Clock className="w-3.5 h-3.5" />
                          )}
                          {r.report_status}
                        </span>
                      </div>

                      {r.is_approved ? (
                        <div className="space-y-3">
                          <div className="bg-slate-50 border border-slate-200 rounded-xl p-3.5 text-sm text-slate-800">
                            <p className="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-1">
                              Approved Summary
                            </p>
                            <p>{r.approved_summary}</p>
                          </div>
                          {r.doctor_recommendations && (
                            <div className="text-xs text-slate-700">
                              <strong>Doctor Recommendations:</strong> {r.doctor_recommendations}
                            </div>
                          )}
                          <p className="text-xs text-slate-500">{r.follow_up_info}</p>
                          <button
                            onClick={() => downloadPatientReport(r.analysis_id)}
                            className="inline-flex items-center gap-1.5 px-4 py-2 rounded-xl bg-teal-600 hover:bg-teal-700 text-white text-xs font-semibold"
                          >
                            <Download className="w-3.5 h-3.5" /> Download Approved Report
                          </button>
                        </div>
                      ) : (
                        <p className="text-xs text-slate-600 bg-amber-50 border border-amber-100 rounded-xl p-3">
                          {r.follow_up_info}
                        </p>
                      )}
                    </div>
                  ))}
                  {filteredReports.length === 0 && (
                    <div className="bg-white border border-dashed border-slate-300 rounded-xl p-6 text-center text-sm text-slate-500">
                      No hospital-reviewed reports available yet.
                    </div>
                  )}
                </div>
              )}
            </div>
          )}

          {/* UPLOAD TAB */}
          {activeTab === "upload" && (
            <form
              onSubmit={handleFileUpload}
              className="max-w-xl bg-white border border-slate-200 rounded-xl p-6 shadow-sm space-y-4"
            >
              <div>
                <h2 className="text-xl font-bold text-[#0f2942] flex items-center gap-2">
                  <Upload className="w-5 h-5 text-teal-600" /> Upload MRI Scan or Past Report
                </h2>
                <p className="text-xs text-slate-500 mt-1">
                  When you upload an <strong>MRI Scan Image</strong> (PNG, JPG, JPEG, WEBP), AI
                  automatically analyzes it and writes a plain-English <strong>text summary</strong>{" "}
                  of potential findings (plus an attention heatmap) in your Reports section.
                </p>
              </div>

              <div>
                <label className="block text-sm font-medium text-slate-700 mb-1.5">
                  Document Type *
                </label>
                <select
                  value={uploadType}
                  onChange={(e) => setUploadType(e.target.value)}
                  className="w-full rounded-xl border border-slate-300 bg-white px-3.5 py-2.5 text-sm"
                >
                  <option value="mri_scan">MRI Scan Image (auto-analyzes with AI)</option>
                  <option value="past_report">Past Medical Report (PDF / Image / TXT)</option>
                </select>
              </div>

              <div>
                <label className="block text-sm font-medium text-slate-700 mb-1.5">
                  Title (Optional)
                </label>
                <input
                  type="text"
                  value={uploadTitle}
                  onChange={(e) => setUploadTitle(e.target.value)}
                  placeholder="e.g. Brain MRI - Dec 2026"
                  className="w-full rounded-xl border border-slate-300 px-3.5 py-2.5 text-sm"
                />
              </div>

              <div>
                <label className="block text-sm font-medium text-slate-700 mb-1.5">
                  Select File *
                </label>
                <input
                  id="patient-file-input"
                  type="file"
                  accept=".png,.jpg,.jpeg,.webp,.pdf,.txt"
                  required
                  onChange={(e) => setUploadFile(e.target.files?.[0] || null)}
                  className="w-full rounded-xl border border-slate-300 px-3 py-2 text-sm bg-slate-50"
                />
              </div>

              <div>
                <label className="block text-sm font-medium text-slate-700 mb-1.5">
                  Send to Hospital for Doctor Approval (Optional)
                </label>
                <select
                  value={uploadHospitalId}
                  onChange={(e) => setUploadHospitalId(e.target.value)}
                  className="w-full rounded-xl border border-slate-300 bg-white px-3.5 py-2.5 text-sm"
                >
                  <option value="">Choose later from Reports</option>
                  {hospitals.map((h) => (
                    <option key={h.id} value={String(h.id)}>
                      {h.hospital_name}
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label className="block text-sm font-medium text-slate-700 mb-1.5">
                  Notes (Optional)
                </label>
                <textarea
                  rows={3}
                  value={uploadNotes}
                  onChange={(e) => setUploadNotes(e.target.value)}
                  placeholder="Add any symptoms, context, or hospital reference..."
                  className="w-full rounded-xl border border-slate-300 px-3.5 py-2 text-sm"
                />
              </div>

              <button
                type="submit"
                disabled={uploading}
                className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl bg-teal-600 hover:bg-teal-700 text-white text-sm font-semibold disabled:opacity-60"
              >
                <Sparkles className="w-4 h-4" />
                {uploading ? "Uploading & Analyzing..." : "Upload & Analyze with AI"}
              </button>
            </form>
          )}

          {/* CONSENT & ACCESS */}
          {activeTab === "consents" && (
            <div className="space-y-5">
              <div className="bg-sky-50 border border-sky-200 rounded-xl p-4 text-xs text-sky-900">
                <strong>Why Consent & Access is required:</strong> In a multi-hospital platform,
                doctors at Hospital B cannot view your MRI scans or reports created at Hospital A
                unless you grant explicit permission here. You can revoke access at any time.
              </div>

              <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                <div className="bg-white border border-slate-200 rounded-xl p-5 shadow-sm space-y-3">
                  <h2 className="text-lg font-bold text-[#0f2942] flex items-center gap-2">
                    <ShieldCheck className="w-5 h-5 text-teal-600" /> Active & Past Consents
                  </h2>
                  {consents.map((c) => (
                    <div
                      key={c.id}
                      className="border border-slate-200 rounded-xl p-3.5 flex items-center justify-between gap-3"
                    >
                      <div>
                        <p className="text-sm font-semibold text-slate-900">{c.hospital_name}</p>
                        <p className="text-xs text-slate-500 capitalize">
                          Status: <strong>{c.consent_status}</strong>
                          {c.expires_at ? ` · Expires ${c.expires_at.slice(0, 10)}` : ""}
                        </p>
                      </div>
                      {c.consent_status === "active" && (
                        <button
                          onClick={() => handleRevokeConsent(c.id)}
                          className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-rose-50 text-rose-700 hover:bg-rose-100 text-xs font-medium"
                        >
                          <Trash2 className="w-3.5 h-3.5" /> Revoke
                        </button>
                      )}
                    </div>
                  ))}
                  {consents.length === 0 && (
                    <p className="text-sm text-slate-500">No consents granted yet.</p>
                  )}
                </div>

                <form
                  onSubmit={handleGrantConsent}
                  className="bg-white border border-slate-200 rounded-xl p-5 shadow-sm space-y-4 h-fit"
                >
                  <h3 className="text-base font-bold text-[#0f2942]">
                    Grant Cross-Hospital Consent
                  </h3>
                  <div>
                    <label className="block text-sm font-medium text-slate-700 mb-1.5">
                      Select Hospital *
                    </label>
                    <select
                      required
                      value={consentHospitalId}
                      onChange={(e) => setConsentHospitalId(e.target.value)}
                      className="w-full rounded-xl border border-slate-300 bg-white px-3 py-2.5 text-sm"
                    >
                      <option value="">Choose a verified hospital</option>
                      {hospitals.map((h) => (
                        <option key={h.id} value={String(h.id)}>
                          {h.hospital_name}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <label className="block text-sm font-medium text-slate-700 mb-1.5">
                      Validity (days)
                    </label>
                    <input
                      type="number"
                      min="1"
                      max="365"
                      value={consentDays}
                      onChange={(e) => setConsentDays(e.target.value)}
                      className="w-full rounded-xl border border-slate-300 px-3 py-2.5 text-sm"
                    />
                  </div>
                  <button
                    type="submit"
                    className="px-4 py-2 rounded-xl bg-teal-600 hover:bg-teal-700 text-white text-sm font-semibold"
                  >
                    Grant Consent
                  </button>
                </form>
              </div>
            </div>
          )}

          {/* PROFILE TAB */}
          {activeTab === "profile" && (
            <form
              onSubmit={handleProfileSave}
              className="max-w-xl bg-white border border-slate-200 rounded-xl p-6 shadow-sm space-y-4"
            >
              <h2 className="text-lg font-bold text-[#0f2942]">My Profile</h2>
              <p className="text-xs text-slate-500">
                Patient ID: <strong className="font-mono text-teal-700">{patientId}</strong>
              </p>
              {user?.patient?.hospital_name && (
                <div className="text-xs bg-slate-50 border border-slate-200 rounded-xl p-3 text-slate-700">
                  <p>
                    <strong>Hospital:</strong> {user.patient.hospital_name}
                  </p>
                  {user.patient.hospital_address && (
                    <p className="mt-0.5">
                      <strong>Address:</strong> {user.patient.hospital_address}
                    </p>
                  )}
                </div>
              )}
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                <div className="sm:col-span-2">
                  <label className="block text-sm font-medium text-slate-700 mb-1">Full Name</label>
                  <input
                    value={profileForm.full_name}
                    onChange={(e) =>
                      setProfileForm((p) => ({ ...p, full_name: e.target.value }))
                    }
                    className="w-full rounded-xl border border-slate-300 px-3 py-2 text-sm"
                  />
                </div>
                <div>
                  <label className="block text-sm font-medium text-slate-700 mb-1">Phone</label>
                  <input
                    value={profileForm.phone}
                    onChange={(e) =>
                      setProfileForm((p) => ({ ...p, phone: e.target.value }))
                    }
                    className="w-full rounded-xl border border-slate-300 px-3 py-2 text-sm"
                  />
                </div>
                <div>
                  <label className="block text-sm font-medium text-slate-700 mb-1">Gender</label>
                  <input
                    value={profileForm.gender}
                    onChange={(e) =>
                      setProfileForm((p) => ({ ...p, gender: e.target.value }))
                    }
                    className="w-full rounded-xl border border-slate-300 px-3 py-2 text-sm"
                  />
                </div>
                <div>
                  <label className="block text-sm font-medium text-slate-700 mb-1">City</label>
                  <input
                    value={profileForm.city}
                    onChange={(e) =>
                      setProfileForm((p) => ({ ...p, city: e.target.value }))
                    }
                    className="w-full rounded-xl border border-slate-300 px-3 py-2 text-sm"
                  />
                </div>
                <div>
                  <label className="block text-sm font-medium text-slate-700 mb-1">State</label>
                  <input
                    value={profileForm.state}
                    onChange={(e) =>
                      setProfileForm((p) => ({ ...p, state: e.target.value }))
                    }
                    className="w-full rounded-xl border border-slate-300 px-3 py-2 text-sm"
                  />
                </div>
              </div>
              <button
                type="submit"
                className="px-5 py-2.5 rounded-xl bg-[#0f2942] hover:bg-[#153a5c] text-white text-sm font-semibold"
              >
                Save Changes
              </button>
            </form>
          )}
        </main>
      </div>
    </div>
  );
}
