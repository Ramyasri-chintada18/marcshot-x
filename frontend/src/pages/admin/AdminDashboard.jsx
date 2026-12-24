import { useCallback, useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import {
  Activity,
  BrainCircuit,
  Building2,
  CheckCircle2,
  Stethoscope,
  Users,
  AlertCircle,
} from "lucide-react";
import AdminSidebar from "../../components/layout/AdminSidebar";
import MetricsCard from "../../components/MetricsCard";
import { useAuth } from "../../context/AuthContext";
import {
  approveAdminHospital,
  getAdminAuditLogs,
  getAdminDoctors,
  getAdminHospitals,
  getAdminStatistics,
  getAdminUsers,
  updateAdminUserStatus,
  verifyAdminDoctor,
} from "../../services/authService";

export default function AdminDashboard() {
  const { user, logout } = useAuth();
  const navigate = useNavigate();

  const [activeTab, setActiveTab] = useState("overview");
  const [stats, setStats] = useState(null);
  const [hospitals, setHospitals] = useState([]);
  const [doctors, setDoctors] = useState([]);
  const [users, setUsers] = useState([]);
  const [logs, setLogs] = useState([]);
  const [message, setMessage] = useState("");
  const [error, setError] = useState("");

  const loadAll = useCallback(async () => {
    setError("");
    try {
      const [s, h, d, u, l] = await Promise.all([
        getAdminStatistics(),
        getAdminHospitals(),
        getAdminDoctors(),
        getAdminUsers(),
        getAdminAuditLogs({ limit: 100 }),
      ]);
      setStats(s);
      setHospitals(h?.items || []);
      setDoctors(d?.items || []);
      setUsers(u?.items || []);
      setLogs(l?.items || []);
    } catch (err) {
      setError(err.message || "Failed to load administration data.");
    }
  }, []);

  useEffect(() => {
    loadAll();
  }, [loadAll]);

  const handleVerifyDoctor = async (doctorProfileId, status) => {
    setError("");
    setMessage("");
    try {
      const res = await verifyAdminDoctor(doctorProfileId, {
        verification_status: status,
        approve_affiliations: status === "verified",
      });
      setMessage(res.message);
      await loadAll();
    } catch (err) {
      setError(err.message);
    }
  };

  const handleApproveHospital = async (hospitalId, status, isActive = true) => {
    setError("");
    setMessage("");
    try {
      const res = await approveAdminHospital(hospitalId, {
        verification_status: status,
        is_active: isActive,
      });
      setMessage(res.message);
      await loadAll();
    } catch (err) {
      setError(err.message);
    }
  };

  const handleToggleUser = async (userId, isActive) => {
    setError("");
    setMessage("");
    try {
      const res = await updateAdminUserStatus(userId, isActive);
      setMessage(res.message);
      await loadAll();
    } catch (err) {
      setError(err.message);
    }
  };

  const handleLogout = async () => {
    await logout();
    navigate("/login", { replace: true });
  };

  return (
    <div className="min-h-screen flex flex-col bg-[#f4f8fc]">
      <header className="h-16 bg-white border-b border-slate-200 px-6 flex items-center justify-between sticky top-0 z-20">
        <div className="flex items-center gap-3">
          <div className="w-9 h-9 rounded-lg bg-[#0f2942] text-white flex items-center justify-center">
            <BrainCircuit className="w-5 h-5" />
          </div>
          <div>
            <h1 className="text-base font-bold text-[#0f2942] leading-tight">NeuroAssist AI</h1>
            <p className="text-xs text-slate-500">Platform Administration Console</p>
          </div>
        </div>
        <div className="text-right">
          <p className="text-sm font-semibold text-slate-900">{user?.full_name}</p>
          <p className="text-xs text-teal-700 font-medium">Super Admin</p>
        </div>
      </header>

      <div className="flex flex-1">
        <AdminSidebar
          activeTab={activeTab}
          onSelectTab={setActiveTab}
          pendingDoctors={stats?.pending_doctor_verifications || 0}
          pendingHospitals={stats?.pending_hospital_requests || 0}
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

          {activeTab === "overview" && stats && (
            <div className="space-y-6">
              <div>
                <h2 className="text-2xl font-bold text-[#0f2942]">Platform Overview</h2>
                <p className="text-sm text-slate-500">
                  Manage hospitals, doctor verifications, users, and audit logs. Private patient MRI
                  images and reports are restricted from Super Admin access.
                </p>
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
                <MetricsCard
                  title="Registered Hospitals"
                  value={stats.total_hospitals}
                  subtitle={`${stats.pending_hospital_requests} pending approval`}
                  icon={Building2}
                  accent="blue"
                />
                <MetricsCard
                  title="Doctors"
                  value={stats.total_doctors}
                  subtitle={`${stats.pending_doctor_verifications} pending verification`}
                  icon={Stethoscope}
                  accent="amber"
                />
                <MetricsCard
                  title="Patients"
                  value={stats.total_patients}
                  subtitle="Unique NA-PAT accounts"
                  icon={Users}
                  accent="emerald"
                />
                <MetricsCard
                  title="Active Users"
                  value={stats.active_users}
                  subtitle={`${stats.inactive_users} inactive`}
                  icon={Activity}
                  accent="slate"
                />
              </div>

              {stats.service_status && (
                <div className="bg-white border border-slate-200 rounded-xl p-5 shadow-sm space-y-3">
                  <h3 className="text-base font-bold text-[#0f2942]">AI Pipeline Service Status</h3>
                  <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3 text-xs">
                    {Object.entries(stats.service_status)
                      .filter(([, v]) => v && typeof v === "object" && "available" in v)
                      .map(([name, info]) => (
                        <div
                          key={name}
                          className="border border-slate-200 rounded-xl p-3 space-y-1 bg-slate-50"
                        >
                          <div className="flex items-center justify-between gap-2">
                            <span className="font-semibold text-slate-800 capitalize">
                              {name.replace(/_/g, " ")}
                            </span>
                            <span
                              className={`px-2 py-0.5 rounded-full text-[10px] font-bold ${
                                info.available
                                  ? "bg-emerald-100 text-emerald-800"
                                  : "bg-amber-100 text-amber-800"
                              }`}
                            >
                              {info.available ? "READY" : "UNAVAILABLE"}
                            </span>
                          </div>
                          <p className="text-[11px] text-slate-500">{info.detail}</p>
                        </div>
                      ))}
                  </div>
                </div>
              )}

              {stats.pipeline_statistics && (
                <div className="bg-white border border-slate-200 rounded-xl p-5 shadow-sm space-y-3">
                  <h3 className="text-base font-bold text-[#0f2942]">Aggregate Pipeline Statistics</h3>
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
                    {[
                      ["Real Model Predictions", stats.pipeline_statistics.real_model_predictions],
                      ["Real LLM Summaries", stats.pipeline_statistics.real_llm_summaries],
                      ["Evaluated Summaries", stats.pipeline_statistics.evaluated_summaries],
                      ["Requiring Revision", stats.pipeline_statistics.summaries_requiring_revision],
                      ["Failed LLM Requests", stats.pipeline_statistics.failed_llm_requests],
                      ["Pending Doctor Reviews", stats.pipeline_statistics.pending_radiologist_reviews],
                      ["Published Reports", stats.pipeline_statistics.published_reports],
                      ["Mock Flagged Re-review", stats.pipeline_statistics.mock_reports_flagged_re_review],
                    ].map(([label, val]) => (
                      <div key={label} className="border border-slate-200 rounded-xl p-3">
                        <p className="text-slate-500 text-[11px]">{label}</p>
                        <p className="text-xl font-bold text-[#0f2942] mt-0.5">{val ?? 0}</p>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}

          {activeTab === "hospitals" && (
            <div className="bg-white border border-slate-200 rounded-xl shadow-sm overflow-hidden">
              <div className="px-5 py-4 border-b border-slate-200">
                <h2 className="text-lg font-bold text-[#0f2942]">Hospital Management</h2>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-sm text-left">
                  <thead className="bg-slate-50 text-slate-600 font-medium border-b">
                    <tr>
                      <th className="px-4 py-3">Hospital</th>
                      <th className="px-4 py-3">Type</th>
                      <th className="px-4 py-3">City / State</th>
                      <th className="px-4 py-3">Status</th>
                      <th className="px-4 py-3 text-right">Actions</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {hospitals.map((h) => (
                      <tr key={h.id}>
                        <td className="px-4 py-3">
                          <p className="font-semibold text-slate-900">{h.hospital_name}</p>
                          <p className="text-xs text-slate-500">
                            {h.hospital_code} · {h.registration_number}
                            {h.is_demo && (
                              <span className="ml-2 px-1.5 py-0.5 rounded bg-sky-100 text-sky-800 text-[10px]">
                                DEMO
                              </span>
                            )}
                          </p>
                        </td>
                        <td className="px-4 py-3 text-slate-600">{h.hospital_type}</td>
                        <td className="px-4 py-3 text-slate-600">
                          {h.city}, {h.state}
                        </td>
                        <td className="px-4 py-3">
                          <span
                            className={`px-2.5 py-0.5 rounded-full text-xs font-medium capitalize ${
                              h.verification_status === "verified"
                                ? "bg-emerald-100 text-emerald-800"
                                : h.verification_status === "rejected"
                                ? "bg-rose-100 text-rose-800"
                                : "bg-amber-100 text-amber-800"
                            }`}
                          >
                            {h.verification_status}
                          </span>
                        </td>
                        <td className="px-4 py-3 text-right space-x-2">
                          {h.verification_status !== "verified" && (
                            <button
                              onClick={() => handleApproveHospital(h.id, "verified", true)}
                              className="px-2.5 py-1 rounded-lg bg-emerald-600 text-white text-xs font-medium hover:bg-emerald-700"
                            >
                              Approve
                            </button>
                          )}
                          {h.verification_status !== "rejected" && (
                            <button
                              onClick={() => handleApproveHospital(h.id, "rejected", false)}
                              className="px-2.5 py-1 rounded-lg bg-rose-600 text-white text-xs font-medium hover:bg-rose-700"
                            >
                              Reject
                            </button>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {activeTab === "doctors" && (
            <div className="bg-white border border-slate-200 rounded-xl shadow-sm overflow-hidden">
              <div className="px-5 py-4 border-b border-slate-200">
                <h2 className="text-lg font-bold text-[#0f2942]">Doctor Verification Queue</h2>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-sm text-left">
                  <thead className="bg-slate-50 text-slate-600 font-medium border-b">
                    <tr>
                      <th className="px-4 py-3">Doctor</th>
                      <th className="px-4 py-3">License / Specialization</th>
                      <th className="px-4 py-3">Affiliations</th>
                      <th className="px-4 py-3">Status</th>
                      <th className="px-4 py-3 text-right">Actions</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {doctors.map((u) => {
                      const d = u.doctor;
                      return (
                        <tr key={u.id}>
                          <td className="px-4 py-3">
                            <p className="font-semibold text-slate-900">{u.full_name}</p>
                            <p className="text-xs text-slate-500">
                              {u.email} · {d?.doctor_id}
                            </p>
                          </td>
                          <td className="px-4 py-3 text-xs text-slate-700">
                            <p className="font-medium">{d?.medical_registration_number}</p>
                            <p className="text-slate-500">
                              {d?.specialization} · {d?.qualification} ({d?.experience_years} yrs)
                            </p>
                          </td>
                          <td className="px-4 py-3 text-xs text-slate-600">
                            {(d?.affiliations || []).map((a) => (
                              <div key={a.affiliation_id}>
                                {a.hospital?.hospital_name} ({a.affiliation_status})
                              </div>
                            ))}
                          </td>
                          <td className="px-4 py-3">
                            <span
                              className={`px-2.5 py-0.5 rounded-full text-xs font-medium capitalize ${
                                d?.verification_status === "verified"
                                  ? "bg-emerald-100 text-emerald-800"
                                  : d?.verification_status === "rejected"
                                  ? "bg-rose-100 text-rose-800"
                                  : "bg-amber-100 text-amber-800"
                              }`}
                            >
                              {d?.verification_status}
                            </span>
                          </td>
                          <td className="px-4 py-3 text-right space-x-2">
                            {d?.verification_status !== "verified" && (
                              <button
                                onClick={() => handleVerifyDoctor(d.id, "verified")}
                                className="px-2.5 py-1 rounded-lg bg-emerald-600 text-white text-xs font-medium hover:bg-emerald-700"
                              >
                                Verify & Approve
                              </button>
                            )}
                            {d?.verification_status !== "rejected" && (
                              <button
                                onClick={() => handleVerifyDoctor(d.id, "rejected")}
                                className="px-2.5 py-1 rounded-lg bg-rose-600 text-white text-xs font-medium hover:bg-rose-700"
                              >
                                Reject
                              </button>
                            )}
                          </td>
                        </tr>
                      );
                    })}
                    {doctors.length === 0 && (
                      <tr>
                        <td colSpan={5} className="px-4 py-8 text-center text-slate-400">
                          No doctors registered yet.
                        </td>
                      </tr>
                    )}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {activeTab === "users" && (
            <div className="bg-white border border-slate-200 rounded-xl shadow-sm overflow-hidden">
              <div className="px-5 py-4 border-b border-slate-200">
                <h2 className="text-lg font-bold text-[#0f2942]">User Management</h2>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-sm text-left">
                  <thead className="bg-slate-50 text-slate-600 font-medium border-b">
                    <tr>
                      <th className="px-4 py-3">Name</th>
                      <th className="px-4 py-3">Email</th>
                      <th className="px-4 py-3">Role</th>
                      <th className="px-4 py-3">Active</th>
                      <th className="px-4 py-3 text-right">Action</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {users.map((u) => (
                      <tr key={u.id}>
                        <td className="px-4 py-3 font-medium text-slate-900">{u.full_name}</td>
                        <td className="px-4 py-3 text-slate-600">{u.email}</td>
                        <td className="px-4 py-3 capitalize text-xs font-semibold text-slate-700">
                          {u.role.replace("_", " ")}
                        </td>
                        <td className="px-4 py-3">
                          <span
                            className={`px-2 py-0.5 rounded-full text-xs font-medium ${
                              u.is_active
                                ? "bg-emerald-100 text-emerald-800"
                                : "bg-rose-100 text-rose-800"
                            }`}
                          >
                            {u.is_active ? "Active" : "Inactive"}
                          </span>
                        </td>
                        <td className="px-4 py-3 text-right">
                          {u.id !== user?.id && (
                            <button
                              onClick={() => handleToggleUser(u.id, !u.is_active)}
                              className="px-2.5 py-1 rounded-lg border border-slate-300 text-xs font-medium hover:bg-slate-50"
                            >
                              {u.is_active ? "Deactivate" : "Activate"}
                            </button>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {activeTab === "audit" && (
            <div className="bg-white border border-slate-200 rounded-xl shadow-sm overflow-hidden">
              <div className="px-5 py-4 border-b border-slate-200">
                <h2 className="text-lg font-bold text-[#0f2942]">Audit Logs</h2>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-xs text-left">
                  <thead className="bg-slate-50 text-slate-600 font-medium border-b">
                    <tr>
                      <th className="px-4 py-3">Timestamp</th>
                      <th className="px-4 py-3">User</th>
                      <th className="px-4 py-3">Action</th>
                      <th className="px-4 py-3">Resource</th>
                      <th className="px-4 py-3">Hospital ID</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {logs.map((entry) => (
                      <tr key={entry.id}>
                        <td className="px-4 py-2.5 text-slate-500 whitespace-nowrap">
                          {entry.timestamp?.slice(0, 19).replace("T", " ")}
                        </td>
                        <td className="px-4 py-2.5 text-slate-800">
                          {entry.user_email || "anonymous"}
                        </td>
                        <td className="px-4 py-2.5 font-mono text-[#0f2942]">{entry.action}</td>
                        <td className="px-4 py-2.5 text-slate-600">
                          {entry.resource_type}
                          {entry.resource_id ? ` #${entry.resource_id}` : ""}
                        </td>
                        <td className="px-4 py-2.5 text-slate-500">
                          {entry.hospital_id ?? "—"}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </main>
      </div>
    </div>
  );
}
