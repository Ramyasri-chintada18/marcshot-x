import { useEffect, useState } from "react";
import { BrowserRouter, Routes, Route, Navigate } from "react-router-dom";
import Navbar from "./components/Navbar";
import Sidebar from "./components/Sidebar";
import Dashboard from "./pages/Dashboard";
import ScanSelection from "./pages/ScanSelection";
import MRIAnalysis from "./pages/MRIAnalysis";
import SummaryReview from "./pages/SummaryReview";
import Evaluation from "./pages/Evaluation";
import { getScans } from "./services/api";

export default function App() {
  const [scans, setScans] = useState([]);
  const [selectedScanId, setSelectedScanId] = useState(null);

  useEffect(() => {
    getScans().then((data) => {
      setScans(data);
      if (data.length > 0) setSelectedScanId(data[0].id);
    });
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
              <Route
                path="/analysis"
                element={<MRIAnalysis scan={selectedScan} />}
              />
              <Route
                path="/review"
                element={
                  <SummaryReview scan={selectedScan} onUpdateScan={handleUpdateScan} />
                }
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
