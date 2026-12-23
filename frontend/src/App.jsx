import { useEffect, useState } from "react";
import { BrowserRouter, Routes, Route, Navigate } from "react-router-dom";
import Navbar from "./components/Navbar";
import Sidebar from "./components/Sidebar";
import Dashboard from "./pages/Dashboard";
import ScanSelection from "./pages/ScanSelection";
import MRIAnalysis from "./pages/MRIAnalysis";
import SummaryReview from "./pages/SummaryReview";
import Evaluation from "./pages/Evaluation";
import { getBackendHealth, getDatasetStatistics, getScans } from "./services/api";

export default function App() {
  const [scans, setScans] = useState([]);
  const [selectedScanId, setSelectedScanId] = useState(null);
  const [backendStatus, setBackendStatus] = useState({ state: "connecting", detail: "Connecting to FastAPI backend..." });
  const [datasetStats, setDatasetStats] = useState(null);

  useEffect(() => {
    let active = true;
    Promise.all([getBackendHealth(), getDatasetStatistics(), getScans(24, "validation")])
      .then(([health, stats, scanList]) => {
        if (!active) return;
        setDatasetStats(stats);
        setScans(scanList);
        if (scanList.length > 0) setSelectedScanId(scanList[0].id);
        const modelReady = health?.model?.available ? "Model loaded" : "Model pending training";
        setBackendStatus({
          state: "connected",
          detail: `API v${health.version} connected · ${stats.total_images} dataset images · ${modelReady}`,
        });
      })
      .catch((err) => {
        if (!active) return;
        setBackendStatus({
          state: "error",
          detail: `Backend unreachable: ${err?.message || "Check http://127.0.0.1:8000"}`,
        });
      });
    return () => {
      active = false;
    };
  }, []);

  const flaggedCount = scans.filter((s) => s.flagged && s.status !== "Approved").length;
  const selectedScan = scans.find((s) => s.id === selectedScanId) || scans[0] || null;

  const handleUpdateScan = (updated) => {
    setScans((prev) => prev.map((s) => (s.id === updated.id ? updated : s)));
  };

  return (
    <BrowserRouter>
      <div className="min-h-screen flex flex-col bg-slate-50">
        <Navbar flaggedCount={flaggedCount} />
        <div
          className={`px-6 py-1.5 text-xs font-medium border-b flex items-center justify-between ${
            backendStatus.state === "connected"
              ? "bg-emerald-50 text-emerald-800 border-emerald-200"
              : backendStatus.state === "error"
              ? "bg-rose-50 text-rose-800 border-rose-200"
              : "bg-slate-100 text-slate-600 border-slate-200"
          }`}
        >
          <span>{backendStatus.detail}</span>
          {datasetStats && (
            <span>
              Train: {datasetStats.splits?.train ?? 0} · Val: {datasetStats.splits?.validation ?? 0} · Test:{" "}
              {datasetStats.splits?.test ?? 0}
            </span>
          )}
        </div>
        <div className="flex flex-1">
          <Sidebar flaggedCount={flaggedCount} />
          <main className="flex-1 p-6 overflow-x-hidden">
            <Routes>
              <Route
                path="/"
                element={<Dashboard scans={scans} onSelectScan={setSelectedScanId} />}
              />
              <Route
                path="/scans"
                element={
                  <ScanSelection
                    scans={scans}
                    selectedScanId={selectedScanId}
                    onSelectScan={setSelectedScanId}
                  />
                }
              />
              <Route path="/analysis" element={<MRIAnalysis scan={selectedScan} />} />
              <Route
                path="/review"
                element={<SummaryReview scan={selectedScan} onUpdateScan={handleUpdateScan} />}
              />
              <Route path="/evaluation" element={<Evaluation />} />
              <Route path="*" element={<Navigate to="/" replace />} />
            </Routes>
          </main>
        </div>
      </div>
    </BrowserRouter>
  );
}
