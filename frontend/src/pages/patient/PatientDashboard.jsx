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
  ShieldCheck,
  Trash2,
  Upload,
} from "lucide-react";
import PatientSidebar from "../../components/layout/PatientSidebar";
import { useAuth } from "../../context/AuthContext";
import {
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

function formatFileSize(bytes) {
  if (!bytes || bytes < 1024) return `${bytes || 0} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function PatientUploadCard({
  upload,
  hospitals = [],
  onSendForReview,
  onDelete,
  sendingId,
}) {
  const [imageUrl, setImageUrl] = useState(null);
  const [targetHospitalId, setTargetHospitalId] = useState(
    upload.sent_to_hospital_id ? String(upload.sent_to_hospital_id) : ""
  );

  const isImage =
    upload.upload_type === "mri_scan" &&
    /\.(png|jpe?g|webp)$/i.test(upload.original_filename || "");

  useEffect(() => {
    let active = true;
    let objImg = null;
    if (isImage) {
      fetchPatientUploadBlobUrl(upload.id, "file")
        .then((url) => {
          objImg = url;
          if (active) setImageUrl(url);
        })
        .catch(() => {});
    }
    return () => {
      active = false;
      if (objImg) window.URL.revokeObjectURL(objImg);
    };
  }, [upload.id, isImage]);

  const statusLabel = upload.examination_status || "Submitted";

  return (
    <div className="bg-white border border-slate-200 rounded-2xl p-5 shadow-sm space-y-4">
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
          {upload.needs_rereview_mock && (
            <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full bg-amber-100 text-amber-800 text-[11px] font-semibold">
              <AlertTriangle className="w-3 h-3" /> Mock Output — Re-review Required
            </span>
          )}
          <span
            className={`px-2.5 py-0.5 rounded-full text-[11px] font-semibold ${
              upload.is_approved
                ? "bg-emerald-100 text-emerald-800"
                : "bg-sky-100 text-sky-800"
            }`}
          >
            {statusLabel}
          </span>
        </div>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-3 gap-4 items-start">
        {isImage && (
          <div className="bg-slate-950 rounded-xl overflow-hidden h-44 flex items-center justify-center">
            {imageUrl ? (
              <img
                src={imageUrl}
                alt={upload.title}
                className="max-h-full max-w-full object-contain"
              />
            ) : (
              <span className="text-xs text-slate-400">Loading scan preview...</span>
            )}
          </div>
        )}

        <div className={isImage ? "md:col-span-2 space-y-2 text-sm text-slate-700" : "md:col-span-3 space-y-2 text-sm text-slate-700"}>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 text-xs bg-slate-50 border border-slate-200 rounded-xl p-3">
            <p>
              <strong className="text-slate-600">Selected Hospital:</strong>{" "}
              {upload.sent_to_hospital_name || "Not yet selected"}
            </p>
            <p>
              <strong className="text-slate-600">Assigned Radiologist:</strong>{" "}
              {upload.assigned_radiologist || "Pending assignment"}
            </p>
            <p>
              <strong className="text-slate-600">Examination Status:</strong>{" "}
              {statusLabel}
            </p>
            <p>
              <strong className="text-slate-600">Approved Report:</strong>{" "}
              {upload.is_approved ? "Available under Doctor Approved" : "Not yet published"}
            </p>
          </div>

          <p className="text-xs text-slate-500 leading-relaxed">
            For patient safety, raw AI predictions, confidence scores, unapproved summaries, and
            internal attention heatmaps are restricted to verified radiologists. Once a doctor
            completes review and approves your report, it will appear under{" "}
            <strong>Doctor Approved</strong>.
          </p>

          {upload.notes && (
            <p className="text-xs text-slate-600">
              <strong>Your Notes:</strong> {upload.notes}
            </p>
          )}
        </div>
      </div>

      {/* Request Doctor Review Bar */}
      {isImage && (
        <div className="rounded-xl bg-slate-50 border border-slate-200 px-3.5 py-2.5 flex flex-wrap items-center justify-between gap-2 text-xs">
          <span className="text-slate-600">
            {upload.sent_to_hospital_name
              ? `Submitted to ${upload.sent_to_hospital_name} for doctor review.`
              : "Choose a verified hospital to request radiologist review:"}
          </span>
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
                : "Request Review"}
            </button>
          </div>
        </div>
      )}

      <div className="flex flex-wrap items-center justify-between gap-2 pt-3 border-t border-slate-100 text-xs">
        <span className="text-[11px] text-slate-400">
          Clinical AI analysis and approval are performed exclusively by verified doctors.
        </span>
        <div className="flex items-center gap-2">
          <button
            onClick={() => downloadPatientUpload(upload.id, upload.original_filename)}
            className="inline-flex items-center gap-1 px-3 py-1.5 rounded-lg bg-teal-50 text-teal-700 hover:bg-teal-100 font-medium"
          >
            <Download className="w-3.5 h-3.5" /> Download File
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

  const [uploadFile, setUploadFile] = useState(null);
  const [uploadType, setUploadType] = useState("mri_scan");
  const [uploadTitle, setUploadTitle] = useState("");
  const [uploadNotes, setUploadNotes] = useState("");
  const [uploading, setUploading] = useState(false);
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
      setMessage(res.message || "Examination submitted for radiologist review.");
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

  const handleSendForReview = async (id, hospitalId) => {
    setSendingId(id);
    setError("");
    setMessage("");
    try {
      const res = await sendPatientUploadForReview(id, hospitalId);
      setMessage(res.message || "Review request sent to hospital.");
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

          {activeTab === "reports" && (
            <div className="space-y-6">
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                <div>
                  <h2 className="text-2xl font-bold text-[#0f2942]">Reports</h2>
                  <p className="text-sm text-slate-500">
                    Track your MRI examinations, request radiologist review, and download
                    doctor-approved reports.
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
                  { key: "approved", label: "Doctor Approved" },
                  { key: "pending", label: "Pending Review" },
                  { key: "past", label: `Uploaded Scans & Past Reports (${uploads.length})` },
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

              {showNewReports && (
                <div className="space-y-3">
                  <h3 className="text-sm font-semibold uppercase tracking-wider text-slate-500">
                    Doctor-Reviewed Reports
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

                      {r.is_approved && !r.re_review_required ? (
                        <div className="space-y-3">
                          <div className="bg-slate-50 border border-slate-200 rounded-xl p-3.5 text-sm text-slate-800 space-y-1.5">
                            <p className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                              Radiologist-Approved Findings
                            </p>
                            <p>{r.reviewed_findings || r.approved_summary}</p>
                            {r.impression && (
                              <p className="text-xs text-slate-700 pt-1">
                                <strong>Impression:</strong> {r.impression}
                              </p>
                            )}
                            {r.radiologist_name && (
                              <p className="text-[11px] text-slate-500">
                                Approved by: {r.radiologist_name}
                                {r.approval_date ? ` · ${r.approval_date}` : ""}
                              </p>
                            )}
                          </div>
                          {r.doctor_recommendations && (
                            <div className="text-xs text-slate-700">
                              <strong>Recommendations:</strong> {r.doctor_recommendations}
                            </div>
                          )}
                          <p className="text-xs text-slate-500">
                            <strong>Follow-up:</strong> {r.follow_up_info}
                          </p>
                          <button
                            onClick={() => downloadPatientReport(r.analysis_id)}
                            className="inline-flex items-center gap-1.5 px-4 py-2 rounded-xl bg-teal-600 hover:bg-teal-700 text-white text-xs font-semibold"
                          >
                            <Download className="w-3.5 h-3.5" /> Download Approved Report
                          </button>
                        </div>
                      ) : (
                        <p className="text-xs text-amber-900 bg-amber-50 border border-amber-200 rounded-xl p-3">
                          {r.re_review_required && (
                            <strong className="block mb-0.5">RE_REVIEW_REQUIRED:</strong>
                          )}
                          {r.follow_up_info}
                        </p>
                      )}
                    </div>
                  ))}
                  {filteredReports.length === 0 && (
                    <div className="bg-white border border-dashed border-slate-300 rounded-xl p-6 text-center text-sm text-slate-500">
                      No doctor-approved reports available yet.
                    </div>
                  )}
                </div>
              )}

              {showUploads && (
                <div className="space-y-4">
                  <h3 className="text-sm font-semibold uppercase tracking-wider text-slate-500">
                    Uploaded MRI Examinations & Past Reports
                  </h3>
                  {uploads.map((u) => (
                    <PatientUploadCard
                      key={u.id}
                      upload={u}
                      hospitals={hospitals}
                      sendingId={sendingId}
                      onSendForReview={handleSendForReview}
                      onDelete={handleDeleteUpload}
                    />
                  ))}
                  {uploads.length === 0 && (
                    <div className="bg-white border border-dashed border-slate-300 rounded-xl p-6 text-center text-sm text-slate-500">
                      No past reports or MRI scans uploaded yet.
                    </div>
                  )}
                </div>
              )}
            </div>
          )}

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
                  Supported formats: PNG, JPG, JPEG, WEBP, PDF, TXT (max 20 MB). Uploaded MRI
                  examinations are routed to your selected hospital for review by a verified doctor.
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
                  <option value="mri_scan">MRI Scan Image</option>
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
                  Send to Hospital for Doctor Review (Optional)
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
                <Upload className="w-4 h-4" />
                {uploading ? "Submitting..." : "Submit Examination"}
              </button>
            </form>
          )}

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
