import { useCallback, useEffect, useState } from "react";
import { useLocation, useNavigate } from "react-router-dom";
import {
  AlertTriangle,
  BrainCircuit,
  Building2,
  CheckCircle2,
  PlayCircle,
  RefreshCw,
  ShieldAlert,
} from "lucide-react";
import DoctorSidebar from "../../components/layout/DoctorSidebar";
import Dashboard from "../Dashboard";
import ScanSelection from "../ScanSelection";
import MRIAnalysis from "../MRIAnalysis";
import SummaryReview from "../SummaryReview";
import Evaluation from "../Evaluation";
import HospitalDropdown from "../../components/auth/HospitalDropdown";
import ExaminationWorkspace from "../../components/doctor/ExaminationWorkspace";
import { useAuth } from "../../context/AuthContext";
import { analyzeImage, getHealth, getScans } from "../../services/api";
import {
  getDoctorPatients,
  requestDoctorAffiliation,
} from "../../services/authService";

const TAB_ROUTES = {
  overview: "/doctor/dashboard",
  scans: "/scans",
  analysis: "/analysis",
  review: "/review",
  evaluation: "/evaluation",
  patients: "/doctor/dashboard?tab=patients",
  affiliations: "/doctor/dashboard?tab=affiliations",
};

export default function DoctorDashboard() {
  const { user, logout, switchHospital, refreshProfile } = useAuth();
  const location = useLocation();
  const navigate = useNavigate();

  const deriveTab = () => {
    const p = location.pathname;
    if (p.startsWith("/scans")) return "scans";
    if (p.startsWith("/analysis")) return "analysis";
    if (p.startsWith("/review")) return "review";
    if (p.startsWith("/evaluation")) return "evaluation";
    const qs = new URLSearchParams(location.search).get("tab");
    if (qs === "patients" || qs === "affiliations") return qs;
    return "overview";
  };

  const [activeTab, setActiveTab] = useState(deriveTab);
  const [scans, setScans] = useState([]);
  const [selectedScanId, setSelectedScanId] = useState(null);
  const [patients, setPatients] = useState([]);
  const [health, setHealth] = useState(null);
  const [loading, setLoading] = useState(false);
  const [runningSample, setRunningSample] = useState(false);
  const [error, setError] = useState("");
  const [message, setMessage] = useState("");
  const [newHospitalId, setNewHospitalId] = useState("");
  const [patientIdForMock, setPatientIdForMock] = useState("");

  const doctor = user?.doctor;
  const isVerified =
    user?.verification_status === "verified" &&
    doctor?.verification_status === "verified";
  const approvedAffiliations = (doctor?.affiliations || []).filter(
    (a) =>
      a.affiliation_status === "approved" &&
      a.hospital?.verification_status === "verified" &&
      a.hospital?.is_active
  );
  const hasActiveHospital = Boolean(user?.active_hospital_id);

  useEffect(() => {
    setActiveTab(deriveTab());
  }, [location.pathname, location.search]);

  const handleSelectTab = (tab) => {
    setActiveTab(tab);
    navigate(TAB_ROUTES[tab] || "/doctor/dashboard");
  };

  const loadClinicalData = useCallback(async () => {
    if (!isVerified || !hasActiveHospital) {
      setScans([]);
      setPatients([]);
      return;
    }
    setLoading(true);
    setError("");
    try {
      const [h, s, p] = await Promise.all([
        getHealth(),
        getScans(),
        getDoctorPatients().catch(() => ({ items: [] })),
      ]);
      setHealth(h);
      setScans(s);
      setPatients(p?.items || []);
      setSelectedScanId((prev) =>
        prev && s.some((x) => x.id === prev) ? prev : s[0]?.id || null
      );
    } catch (err) {
      setError(err.message || "Unable to load clinical data.");
    } finally {
      setLoading(false);
    }
  }, [isVerified, hasActiveHospital]);

  useEffect(() => {
    loadClinicalData();
  }, [loadClinicalData, user?.active_hospital_id]);

  const handleHospitalSwitch = async (hid) => {
    if (!hid) return;
    setError("");
    setMessage("");
    try {
      await switchHospital(Number(hid));
      setMessage("Active hospital switched successfully.");
    } catch (err) {
      setError(err.message);
    }
  };

  const handleRunSampleAnalysis = async () => {
    setRunningSample(true);
    setError("");
    setMessage("");
    try {
      const sampleId = `MRI_DEMO_${Date.now().toString().slice(-4)}`;
      const res = await analyzeImage(sampleId, patientIdForMock || null);
      await loadClinicalData();
      if (res?.analysis?.analysis_id) {
        setSelectedScanId(res.analysis.analysis_id);
      }
      setMessage(`Analysis created: ${res?.analysis?.analysis_id}`);
    } catch (err) {
      setError(err.message);
    } finally {
      setRunningSample(false);
    }
  };

  const handleRequestAffiliation = async (e) => {
    e.preventDefault();
    if (!newHospitalId) return;
    setError("");
    setMessage("");
    try {
      const res = await requestDoctorAffiliation(newHospitalId);
      setMessage(res.message);
      setNewHospitalId("");
      await refreshProfile();
    } catch (err) {
      setError(err.message);
    }
  };

  const handleLogout = async () => {
    await logout();
    navigate("/login", { replace: true });
  };

  const flaggedCount = scans.filter(
    (s) => s.flagged && s.status !== "Approved"
  ).length;
  const selectedScan =
    scans.find((s) => s.id === selectedScanId) || scans[0] || null;

  const handleUpdateScan = (updated) => {
    setScans((prev) => prev.map((s) => (s.id === updated.id ? updated : s)));
  };

  return (
    <div className="min-h-screen flex flex-col bg-[#f4f8fc]">
      {/* Top Navbar */}
      <header className="h-16 bg-white border-b border-slate-200 px-6 flex items-center justify-between sticky top-0 z-20 gap-4">
        <div className="flex items-center gap-3 min-w-0">
          <div className="w-9 h-9 rounded-lg bg-[#0f2942] text-white flex items-center justify-center shrink-0">
            <BrainCircuit className="w-5 h-5" />
          </div>
          <div className="truncate">
            <h1 className="text-base font-bold text-[#0f2942] leading-tight truncate">
              NeuroAssist AI
            </h1>
            <p className="text-xs text-slate-500 truncate">
              {user?.active_hospital?.hospital_name || "No active hospital selected"}
            </p>
          </div>
        </div>

        <div className="flex items-center gap-3 flex-wrap justify-end">
          {isVerified && approvedAffiliations.length > 0 && (
            <div className="flex items-center gap-2">
              <Building2 className="w-4 h-4 text-teal-700 hidden sm:block" />
              <select
                aria-label="Switch authorized hospital"
                value={user?.active_hospital_id ? String(user.active_hospital_id) : ""}
                onChange={(e) => handleHospitalSwitch(e.target.value)}
                className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-800 focus:ring-2 focus:ring-teal-500"
              >
                <option value="">Select hospital...</option>
                {approvedAffiliations.map((a) => (
                  <option key={a.hospital.id} value={String(a.hospital.id)}>
                    {a.hospital.hospital_name}
                  </option>
                ))}
              </select>
            </div>
          )}

          <div className="text-right hidden md:block">
            <p className="text-xs font-semibold text-slate-900">{user?.full_name}</p>
            <p className="text-[11px] text-slate-500">
              {doctor?.specialization} · {doctor?.doctor_id}
            </p>
          </div>
        </div>
      </header>

      <div className="flex flex-1">
        <DoctorSidebar
          activeTab={activeTab}
          onSelectTab={handleSelectTab}
          flaggedCount={flaggedCount}
          onLogout={handleLogout}
        />

        <main className="flex-1 p-6 overflow-x-hidden space-y-5">
          {!isVerified && (
            <div className="rounded-xl bg-amber-50 border border-amber-200 p-4 text-sm text-amber-900 flex items-start gap-3">
              <ShieldAlert className="w-5 h-5 shrink-0 mt-0.5 text-amber-600" />
              <div>
                <p className="font-semibold">
                  Doctor Verification Status: {String(doctor?.verification_status || "pending").toUpperCase()}
                </p>
                <p className="text-xs text-amber-800 mt-1">
                  Clinical permissions (MRI analysis, patient records, summaries, and report
                  approval) remain locked until a Super Admin verifies your medical credentials and
                  hospital affiliation.
                </p>
              </div>
            </div>
          )}

          {isVerified && !hasActiveHospital && (
            <div className="rounded-xl bg-sky-50 border border-sky-200 p-4 text-sm text-sky-900">
              Please select an authorized hospital from the top dropdown (or request an affiliation
              under <strong>Hospitals</strong>) to access clinical workflows.
            </div>
          )}

          {error && (
            <div className="rounded-xl bg-rose-50 border border-rose-200 px-4 py-2.5 text-xs text-rose-800 flex items-center gap-2">
              <AlertTriangle className="w-4 h-4 shrink-0" />
              <span>{error}</span>
            </div>
          )}
          {message && (
            <div className="rounded-xl bg-emerald-50 border border-emerald-200 px-4 py-2.5 text-xs text-emerald-800 flex items-center gap-2">
              <CheckCircle2 className="w-4 h-4 shrink-0" />
              <span>{message}</span>
            </div>
          )}

          {/* Action bar for verified doctors */}
          {isVerified && hasActiveHospital && activeTab !== "patients" && activeTab !== "affiliations" && (
            <div className="bg-white border border-slate-200 rounded-xl px-4 py-3 flex flex-wrap items-center justify-between gap-3 text-xs">
              <div className="text-slate-600">
                <strong>Authorized Patients:</strong> {patients.length} ·{" "}
                <strong>Hospital Analyses:</strong> {scans.length}
                {health?.mock_mode && (
                  <span className="ml-2 px-2 py-0.5 rounded-full bg-amber-100 text-amber-800 font-semibold">
                    MOCK_MODE
                  </span>
                )}
              </div>
              <div className="flex flex-wrap items-center gap-2">
                {health?.mock_mode && (
                  <>
                    <select
                      value={patientIdForMock}
                      onChange={(e) => setPatientIdForMock(e.target.value)}
                      className="rounded-lg border border-slate-300 px-2 py-1 text-xs bg-white"
                    >
                      <option value="">Unassigned demo scan</option>
                      {patients.map((p) => (
                        <option key={p.id} value={String(p.id)}>
                          {p.full_name} ({p.patient_id})
                        </option>
                      ))}
                    </select>
                    <button
                      onClick={handleRunSampleAnalysis}
                      disabled={runningSample}
                      className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-teal-600 text-white font-medium hover:bg-teal-700 disabled:opacity-50"
                    >
                      <PlayCircle className="w-3.5 h-3.5" />
                      {runningSample ? "Running..." : "Run Sample Mock Analysis"}
                    </button>
                  </>
                )}
                <button
                  onClick={loadClinicalData}
                  disabled={loading}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-slate-300 bg-white text-slate-700 font-medium hover:bg-slate-50"
                >
                  <RefreshCw className={`w-3.5 h-3.5 ${loading ? "animate-spin" : ""}`} />
                  Refresh
                </button>
              </div>
            </div>
          )}

          {/* Tab Content — reuses existing AI & MRI components */}
          {activeTab === "overview" && isVerified && hasActiveHospital && (
            <Dashboard scans={scans} onSelectScan={setSelectedScanId} />
          )}
          {activeTab === "scans" && isVerified && hasActiveHospital && (
            <ScanSelection
              scans={scans}
              selectedScanId={selectedScanId}
              onSelectScan={setSelectedScanId}
            />
          )}
          {activeTab === "analysis" && isVerified && hasActiveHospital && (
            <MRIAnalysis scan={selectedScan} />
          )}
          {activeTab === "review" && isVerified && hasActiveHospital && (
            <div className="space-y-6">
              <ExaminationWorkspace scanId={selectedScan?.id} onRefreshList={loadClinicalData} />
              <SummaryReview scan={selectedScan} onUpdateScan={handleUpdateScan} />
            </div>
          )}
          {activeTab === "evaluation" && isVerified && <Evaluation />}

          {activeTab === "patients" && (
            <div className="bg-white border border-slate-200 rounded-xl shadow-sm overflow-hidden">
              <div className="px-5 py-4 border-b border-slate-200">
                <h2 className="text-lg font-bold text-[#0f2942]">Authorized Patients</h2>
                <p className="text-xs text-slate-500">
                  Patients scoped to your active hospital or with active consent.
                </p>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-sm text-left">
                  <thead className="bg-slate-50 text-slate-600 font-medium border-b border-slate-200">
                    <tr>
                      <th className="px-5 py-3">Patient ID</th>
                      <th className="px-5 py-3">Name</th>
                      <th className="px-5 py-3">Location</th>
                      <th className="px-5 py-3">Hospital Exams</th>
                      <th className="px-5 py-3">Consent</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {patients.map((p) => (
                      <tr key={p.id}>
                        <td className="px-5 py-3 font-mono text-xs font-semibold text-[#0f2942]">
                          {p.patient_id}
                        </td>
                        <td className="px-5 py-3 text-slate-800">{p.full_name}</td>
                        <td className="px-5 py-3 text-slate-600">
                          {p.city}, {p.state}
                        </td>
                        <td className="px-5 py-3 text-slate-700">{p.analyses_at_hospital}</td>
                        <td className="px-5 py-3">
                          {p.has_active_consent ? (
                            <span className="px-2 py-0.5 rounded-full text-xs bg-emerald-100 text-emerald-800">
                              Active
                            </span>
                          ) : (
                            <span className="text-xs text-slate-400">Hospital record</span>
                          )}
                        </td>
                      </tr>
                    ))}
                    {patients.length === 0 && (
                      <tr>
                        <td colSpan={5} className="px-5 py-8 text-center text-slate-400 text-sm">
                          No authorized patients assigned to this hospital yet.
                        </td>
                      </tr>
                    )}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {activeTab === "affiliations" && (
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
              <div className="bg-white border border-slate-200 rounded-xl p-5 shadow-sm space-y-3">
                <h2 className="text-lg font-bold text-[#0f2942]">My Hospital Affiliations</h2>
                {(doctor?.affiliations || []).map((a) => (
                  <div
                    key={a.affiliation_id}
                    className="border border-slate-200 rounded-xl p-3.5 flex items-center justify-between gap-3"
                  >
                    <div>
                      <p className="text-sm font-semibold text-slate-900">
                        {a.hospital?.hospital_name}
                      </p>
                      <p className="text-xs text-slate-500">
                        {a.hospital?.city}, {a.hospital?.state} · {a.hospital?.hospital_type}
                      </p>
                    </div>
                    <span
                      className={`px-2.5 py-0.5 rounded-full text-xs font-medium capitalize ${
                        a.affiliation_status === "approved"
                          ? "bg-emerald-100 text-emerald-800"
                          : a.affiliation_status === "rejected"
                          ? "bg-rose-100 text-rose-800"
                          : "bg-amber-100 text-amber-800"
                      }`}
                    >
                      {a.affiliation_status}
                    </span>
                  </div>
                ))}
                {(doctor?.affiliations || []).length === 0 && (
                  <p className="text-sm text-slate-500">No hospital affiliations yet.</p>
                )}
              </div>

              <form
                onSubmit={handleRequestAffiliation}
                className="bg-white border border-slate-200 rounded-xl p-5 shadow-sm space-y-4 h-fit"
              >
                <h3 className="text-base font-bold text-[#0f2942]">
                  Request Additional Hospital Affiliation
                </h3>
                <HospitalDropdown
                  id="request-aff-hospital"
                  label="Select Verified Hospital"
                  value={newHospitalId}
                  onChange={setNewHospitalId}
                  required
                  onRequestNewHospital={() => navigate("/hospital/register")}
                />
                <button
                  type="submit"
                  disabled={!newHospitalId}
                  className="px-4 py-2 rounded-xl bg-teal-600 hover:bg-teal-700 text-white text-sm font-medium disabled:opacity-50"
                >
                  Submit Affiliation Request
                </button>
              </form>
            </div>
          )}
        </main>
      </div>
    </div>
  );
}
