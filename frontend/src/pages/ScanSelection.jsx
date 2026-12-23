import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { Search, AlertTriangle, CheckCircle2, Clock } from "lucide-react";

const filters = ["All", "Flagged", "Pending", "Approved", "Rejected"];

export default function ScanSelection({ scans = [], selectedScanId, onSelectScan }) {
  const [query, setQuery] = useState("");
  const [activeFilter, setActiveFilter] = useState("All");
  const navigate = useNavigate();

  const filtered = scans.filter((scan) => {
    const matchesQuery =
      scan.id.toLowerCase().includes(query.toLowerCase()) ||
      scan.patientName.toLowerCase().includes(query.toLowerCase()) ||
      scan.predictedClass.toLowerCase().includes(query.toLowerCase());

    if (!matchesQuery) return false;
    if (activeFilter === "All") return true;
    if (activeFilter === "Flagged") return scan.flagged;
    return scan.status === activeFilter;
  });

  const handleOpen = (id) => {
    onSelectScan?.(id);
    navigate("/analysis");
  };

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold text-slate-900">Scan Selection</h2>
        <p className="text-sm text-slate-500 mt-1">
          Search and filter MRI scans to inspect heatmaps, prediction scores, and AI summaries.
        </p>
      </div>

      {/* Search & Filters */}
      <div className="flex flex-col sm:flex-row gap-3 items-stretch sm:items-center justify-between">
        <div className="relative flex-1 max-w-md">
          <Search className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search by scan ID, patient, or prediction..."
            className="w-full pl-9 pr-3 py-2 text-sm bg-white border border-slate-200 rounded-lg focus:outline-none focus:ring-2 focus:ring-clinical-500"
          />
        </div>
        <div className="flex flex-wrap gap-2">
          {filters.map((f) => (
            <button
              key={f}
              onClick={() => setActiveFilter(f)}
              className={`px-3 py-1.5 rounded-lg text-xs font-medium border transition-colors ${
                activeFilter === f
                  ? "bg-clinical-600 text-white border-clinical-600"
                  : "bg-white text-slate-600 border-slate-200 hover:bg-slate-50"
              }`}
            >
              {f}
            </button>
          ))}
        </div>
      </div>

      {/* Scan Grid */}
      <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-4">
        {filtered.map((scan) => {
          const isSelected = scan.id === selectedScanId;
          return (
            <div
              key={scan.id}
              onClick={() => onSelectScan?.(scan.id)}
              className={`bg-white rounded-xl border p-4 cursor-pointer transition-all shadow-sm hover:shadow-md ${
                isSelected ? "border-clinical-600 ring-2 ring-clinical-100" : "border-slate-200"
              }`}
            >
              <div className="flex items-start justify-between gap-2">
                <div>
                  <p className="text-sm font-semibold text-slate-900">{scan.id}</p>
                  <p className="text-xs text-slate-500">
                    {scan.patientName} · {scan.modality} · {scan.date}
                  </p>
                </div>
                {scan.flagged && (
                  <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[11px] font-medium bg-amber-100 text-amber-800">
                    <AlertTriangle className="w-3 h-3" /> Flagged
                  </span>
                )}
              </div>

              <div className="mt-4 flex items-center justify-between text-xs">
                <span className="font-medium text-slate-700">
                  Prediction: <span className="text-slate-900">{scan.predictedClass}</span>
                </span>
                <span className="text-slate-600">
                  Confidence: {(scan.confidence * 100).toFixed(0)}%
                </span>
              </div>

              <div className="mt-3 flex items-center justify-between pt-3 border-t border-slate-100">
                <span className="inline-flex items-center gap-1 text-xs text-slate-600">
                  {scan.status === "Approved" ? (
                    <CheckCircle2 className="w-3.5 h-3.5 text-emerald-600" />
                  ) : (
                    <Clock className="w-3.5 h-3.5 text-slate-400" />
                  )}
                  {scan.status}
                </span>
                <button
                  onClick={(e) => {
                    e.stopPropagation();
                    handleOpen(scan.id);
                  }}
                  className="text-xs font-medium text-clinical-600 hover:text-clinical-700"
                >
                  Open Analysis →
                </button>
              </div>
            </div>
          );
        })}
        {filtered.length === 0 && (
          <div className="col-span-full bg-white border border-dashed border-slate-300 rounded-xl p-10 text-center text-sm text-slate-500">
            No MRI scans match your current filter.
          </div>
        )}
      </div>
    </div>
  );
}
