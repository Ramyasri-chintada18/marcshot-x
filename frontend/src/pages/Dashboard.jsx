import { useNavigate } from "react-router-dom";
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Clock,
  ArrowRight,
} from "lucide-react";
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  PieChart,
  Pie,
  Cell,
} from "recharts";
import MetricsCard from "../components/MetricsCard";

const PIE_COLORS = ["#0284c7", "#f59e0b", "#10b981", "#64748b"];

export default function Dashboard({ scans = [], onSelectScan }) {
  const navigate = useNavigate();

  const totalScans = scans.length;
  const flaggedCount = scans.filter((s) => s.flagged).length;
  const pendingCount = scans.filter((s) => s.status === "Pending").length;
  const avgConfidence = totalScans
    ? ((scans.reduce((sum, s) => sum + s.confidence, 0) / totalScans) * 100).toFixed(1)
    : "0.0";

  const classDistribution = ["Glioma", "Meningioma", "Pituitary", "No Tumor"].map((label) => ({
    name: label,
    count: scans.filter((s) => s.predictedClass === label).length,
  }));

  const statusData = [
    { name: "Approved", value: scans.filter((s) => s.status === "Approved").length },
    { name: "Pending", value: scans.filter((s) => s.status === "Pending").length },
    { name: "Flagged", value: flaggedCount },
    { name: "Rejected", value: scans.filter((s) => s.status === "Rejected").length },
  ].filter((d) => d.value > 0);

  const openCase = (id) => {
    onSelectScan?.(id);
    navigate("/analysis");
  };

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold text-slate-900">Radiologist Dashboard</h2>
        <p className="text-sm text-slate-500 mt-1">
          Overview of AI-assisted MRI classifications, uncertainty flags, and pending reviews.
        </p>
      </div>

      {/* KPI Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <MetricsCard
          title="Total Scans"
          value={totalScans}
          subtitle="Loaded in queue"
          icon={Activity}
          accent="blue"
        />
        <MetricsCard
          title="Flagged for Review"
          value={flaggedCount}
          subtitle="High uncertainty cases"
          icon={AlertTriangle}
          accent="amber"
        />
        <MetricsCard
          title="Pending Approvals"
          value={pendingCount}
          subtitle="Awaiting radiologist sign-off"
          icon={Clock}
          accent="slate"
        />
        <MetricsCard
          title="Avg. Confidence"
          value={`${avgConfidence}%`}
          subtitle="Across all predictions"
          icon={CheckCircle2}
          accent="emerald"
        />
      </div>

      {/* Charts */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-white border border-slate-200 rounded-xl p-5 shadow-sm">
          <h3 className="text-base font-semibold text-slate-900 mb-4">
            Prediction Class Distribution
          </h3>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={classDistribution}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="name" tick={{ fontSize: 12 }} />
                <YAxis allowDecimals={false} tick={{ fontSize: 12 }} />
                <Tooltip />
                <Bar dataKey="count" fill="#0284c7" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="bg-white border border-slate-200 rounded-xl p-5 shadow-sm">
          <h3 className="text-base font-semibold text-slate-900 mb-4">
            Review Status Breakdown
          </h3>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <PieChart>
                <Pie
                  data={statusData}
                  dataKey="value"
                  nameKey="name"
                  cx="50%"
                  cy="50%"
                  outerRadius={85}
                  label
                >
                  {statusData.map((_, idx) => (
                    <Cell key={idx} fill={PIE_COLORS[idx % PIE_COLORS.length]} />
                  ))}
                </Pie>
                <Tooltip />
              </PieChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Recent & Flagged Cases Table */}
      <div className="bg-white border border-slate-200 rounded-xl shadow-sm overflow-hidden">
        <div className="px-5 py-4 border-b border-slate-200 flex items-center justify-between">
          <h3 className="text-base font-semibold text-slate-900">
            Recent & Flagged MRI Cases
          </h3>
          <button
            onClick={() => navigate("/scans")}
            className="text-sm font-medium text-clinical-600 hover:text-clinical-700 flex items-center gap-1"
          >
            View all scans <ArrowRight className="w-4 h-4" />
          </button>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-sm text-left">
            <thead className="bg-slate-50 text-slate-600 font-medium border-b border-slate-200">
              <tr>
                <th className="px-5 py-3">Scan ID</th>
                <th className="px-5 py-3">Patient</th>
                <th className="px-5 py-3">Prediction</th>
                <th className="px-5 py-3">Confidence</th>
                <th className="px-5 py-3">Flag</th>
                <th className="px-5 py-3">Status</th>
                <th className="px-5 py-3 text-right">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {scans.map((scan) => (
                <tr key={scan.id} className="hover:bg-slate-50">
                  <td className="px-5 py-3 font-medium text-slate-900">{scan.id}</td>
                  <td className="px-5 py-3 text-slate-600">
                    {scan.patientName} ({scan.patientId})
                  </td>
                  <td className="px-5 py-3 text-slate-800">{scan.predictedClass}</td>
                  <td className="px-5 py-3 text-slate-700">
                    {(scan.confidence * 100).toFixed(0)}%
                  </td>
                  <td className="px-5 py-3">
                    {scan.flagged ? (
                      <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-xs font-medium bg-amber-100 text-amber-800">
                        <AlertTriangle className="w-3 h-3" /> Flagged
                      </span>
                    ) : (
                      <span className="text-xs text-slate-400">Normal</span>
                    )}
                  </td>
                  <td className="px-5 py-3">
                    <span
                      className={`inline-flex px-2.5 py-0.5 rounded-full text-xs font-medium ${
                        scan.status === "Approved"
                          ? "bg-emerald-100 text-emerald-800"
                          : scan.status === "Rejected"
                          ? "bg-rose-100 text-rose-800"
                          : "bg-slate-100 text-slate-700"
                      }`}
                    >
                      {scan.status}
                    </span>
                  </td>
                  <td className="px-5 py-3 text-right">
                    <button
                      onClick={() => openCase(scan.id)}
                      className="text-xs font-medium text-clinical-600 hover:text-clinical-700"
                    >
                      Open Viewer
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
