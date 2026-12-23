import { useCallback, useEffect, useState } from "react";
import { BrowserRouter, Routes, Route, Navigate } from "react-router-dom";
import { RefreshCw, PlayCircle, Wifi, WifiOff, AlertTriangle } from "lucide-react";
import Navbar from "./components/Navbar";
import Sidebar from "./components/Sidebar";
import Dashboard from "./pages/Dashboard";
import ScanSelection from "./pages/ScanSelection";
import MRIAnalysis from "./pages/MRIAnalysis";
import SummaryReview from "./pages/SummaryReview";
import Evaluation from "./pages/Evaluation";
<<<<<<< Updated upstream
import { getBackendHealth, getDatasetStatistics, getScans } from "./services/api";
=======
import { analyzeImage, getHealth, getScans } from "./services/api";
>>>>>>> Stashed changes

export default function App() {
  const [scans, setScans] = useState([]);
  const [selectedScanId, setSelectedScanId] = useState(null);
<<<<<<< Updated upstream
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
=======
  const [health, setHealth] = useState(null);
  const [loading, setLoading] = useState(true);
  const [runningSample, setRunningSample] = useState(false);
  const [error, setError] = useState("");

  const loadBackendData = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const [healthData, scanData] = await Promise.all([getHealth(), getScans()]);
      setHealth(healthData);
      setScans(scanData);
      setSelectedScanId((prev) =>
        prev && scanData.some((s) => s.id === prev)
          ? prev
          : scanData[0]?.id || null
      );
    } catch (err) {
      setHealth(null);
      setError(err.message || "Unable to connect to the FastAPI backend.");
    } finally {
      setLoading(false);
    }
>>>>>>> Stashed changes
  }, []);

  useEffect(() => {
    loadBackendData();
  }, [loadBackendData]);

  const handleRunSampleAnalysis = async () => {
    setRunningSample(true);
    setError("");
    try {
      const sampleId = `MRI_DEMO_${Date.now().toString().slice(-4)}`;
      const result = await analyzeImage(sampleId);
      await loadBackendData();
      if (result?.analysis?.analysis_id) {
        setSelectedScanId(result.analysis.analysis_id);
      }
    } catch (err) {
      setError(err.message || "Failed to run sample analysis.");
    } finally {
      setRunningSample(false);
    }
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
          <main className="flex-1 p-6 overflow-x-hidden space-y-5">
            {/* Live backend connection status banner */}
            <div
              className={`rounded-xl border px-4 py-2.5 flex flex-wrap items-center justify-between gap-3 text-xs ${
                error
                  ? "bg-rose-50 border-rose-200 text-rose-800"
                  : health?.mock_mode
                  ? "bg-amber-50 border-amber-200 text-amber-800"
                  : health
                  ? "bg-emerald-50 border-emerald-200 text-emerald-800"
                  : "bg-slate-100 border-slate-200 text-slate-600"
              }`}
            >
              <div className="flex items-center gap-2">
                {error ? (
                  <WifiOff className="w-4 h-4 shrink-0" />
                ) : health?.mock_mode ? (
                  <AlertTriangle className="w-4 h-4 shrink-0" />
                ) : (
                  <Wifi className="w-4 h-4 shrink-0" />
                )}
                <span>
                  {error
                    ? `Backend disconnected: ${error}`
                    : loading
                    ? "Connecting to NeuroAssist AI backend..."
                    : health?.mock_mode
                    ? "Connected to backend in MOCK_MODE (development outputs only — not real clinical results)."
                    : `Connected to ${health?.app_name || "NeuroAssist AI"} API v${health?.version || "1.0.0"}.`}
                </span>
              </div>

              <div className="flex items-center gap-2">
                {health?.mock_mode && (
                  <button
                    onClick={handleRunSampleAnalysis}
                    disabled={runningSample}
                    className="inline-flex items-center gap-1.5 px-3 py-1 rounded-lg bg-amber-600 text-white font-medium hover:bg-amber-700 disabled:opacity-50"
                  >
                    <PlayCircle className="w-3.5 h-3.5" />
                    {runningSample ? "Running..." : "Run Sample Mock Analysis"}
                  </button>
                )}
                <button
                  onClick={loadBackendData}
                  disabled={loading}
                  className="inline-flex items-center gap-1.5 px-3 py-1 rounded-lg bg-white border border-slate-300 text-slate-700 font-medium hover:bg-slate-50 disabled:opacity-50"
                >
                  <RefreshCw className={`w-3.5 h-3.5 ${loading ? "animate-spin" : ""}`} />
                  Refresh
                </button>
              </div>
            </div>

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
