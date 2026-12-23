import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { AlertTriangle, FileCheck2 } from "lucide-react";
import MRIViewer from "../components/MRIViewer";
import HeatmapViewer from "../components/HeatmapViewer";
import PredictionCard from "../components/PredictionCard";

const viewModes = [
  { key: "side-by-side", label: "Side-by-Side" },
  { key: "original", label: "Original" },
  { key: "overlay", label: "Overlay" },
  { key: "heatmap", label: "Heatmap Only" },
];

export default function MRIAnalysis({ scan }) {
  const [viewMode, setViewMode] = useState("side-by-side");
  const navigate = useNavigate();

  if (!scan) {
    return (
      <div className="bg-white border border-slate-200 rounded-xl p-10 text-center text-sm text-slate-500">
        No MRI scan selected. Please select a scan from the Scan Selection page.
      </div>
    );
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div>
          <div className="flex items-center gap-2">
            <h2 className="text-2xl font-bold text-slate-900">MRI Analysis — {scan.id}</h2>
            {scan.flagged && (
              <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-xs font-medium bg-amber-100 text-amber-800">
                <AlertTriangle className="w-3.5 h-3.5" /> Flagged
              </span>
            )}
          </div>
          <p className="text-sm text-slate-500 mt-1">
            Patient: {scan.patientName} ({scan.patientId}) · Modality: {scan.modality} · Date: {scan.date}
          </p>
        </div>

        <button
          onClick={() => navigate("/review")}
          className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-clinical-600 text-white text-sm font-medium hover:bg-clinical-700 transition-colors"
        >
          <FileCheck2 className="w-4 h-4" /> Review & Approve Summary
        </button>
      </div>

      {/* View Mode Toggle */}
      <div className="flex flex-wrap gap-2">
        {viewModes.map(({ key, label }) => (
          <button
            key={key}
            onClick={() => setViewMode(key)}
            className={`px-3 py-1.5 rounded-lg text-xs font-medium border transition-colors ${
              viewMode === key
                ? "bg-slate-900 text-white border-slate-900"
                : "bg-white text-slate-600 border-slate-200 hover:bg-slate-50"
            }`}
          >
            {label}
          </button>
        ))}
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-3 gap-6">
        <div className="xl:col-span-2">
          {viewMode === "side-by-side" && (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              <MRIViewer imageUrl={scan.imageUrl} title="Original MRI" />
              <HeatmapViewer imageUrl={scan.imageUrl} heatmapUrl={scan.heatmapUrl} mode="overlay" />
            </div>
          )}
          {viewMode === "original" && (
            <MRIViewer imageUrl={scan.imageUrl} title="Original MRI" />
          )}
          {viewMode === "overlay" && (
            <HeatmapViewer imageUrl={scan.imageUrl} heatmapUrl={scan.heatmapUrl} mode="overlay" />
          )}
          {viewMode === "heatmap" && (
            <HeatmapViewer imageUrl={scan.imageUrl} heatmapUrl={scan.heatmapUrl} mode="heatmap" />
          )}
        </div>

        <div className="space-y-4">
          <PredictionCard scan={scan} />
          <div className="bg-white border border-slate-200 rounded-xl p-5 shadow-sm">
            <p className="text-xs font-semibold uppercase tracking-wider text-slate-400">
              AI Summary Preview
            </p>
            <p className="text-sm text-slate-700 mt-2 leading-relaxed">{scan.aiSummary}</p>
          </div>
        </div>
      </div>
    </div>
  );
}
