import { useEffect, useState } from "react";
import { Layers } from "lucide-react";
import api from "../services/api";

function useAuthImage(rawUrl) {
  const [resolved, setResolved] = useState(null);

  useEffect(() => {
    if (!rawUrl) {
      setResolved(null);
      return;
    }
    const isProtected =
      rawUrl.includes("/api/v1/images/") ||
      rawUrl.includes("/api/v1/heatmaps/") ||
      rawUrl.includes("/api/v1/patients/uploads/");
    if (!isProtected) {
      setResolved(rawUrl);
      return;
    }

    let reqUrl = rawUrl;
    try {
      if (rawUrl.startsWith("http://") || rawUrl.startsWith("https://")) {
        const parsed = new URL(rawUrl);
        reqUrl = `${parsed.pathname}${parsed.search}`;
      }
    } catch {
      reqUrl = rawUrl;
    }

    let active = true;
    let objUrl = null;
    api
      .get(reqUrl, { responseType: "blob", baseURL: "" })
      .then((res) => {
        objUrl = window.URL.createObjectURL(new Blob([res.data]));
        if (active) setResolved(objUrl);
      })
      .catch(() => {
        if (active) setResolved(null);
      });

    return () => {
      active = false;
      if (objUrl) window.URL.revokeObjectURL(objUrl);
    };
  }, [rawUrl]);

  return resolved;
}

export default function HeatmapViewer({
  imageUrl,
  heatmapUrl,
  mode = "overlay",
}) {
  const [opacity, setOpacity] = useState(55);
  const safeBase = useAuthImage(mode === "overlay" ? imageUrl : null);
  const safeHeat = useAuthImage(heatmapUrl);

  return (
    <div className="bg-white border border-slate-200 rounded-xl overflow-hidden shadow-sm flex flex-col">
      <div className="px-4 py-3 border-b border-slate-200 flex items-center justify-between">
        <h4 className="text-sm font-semibold text-slate-900">
          {mode === "heatmap" ? "Grad-CAM Heatmap" : "Heatmap Overlay"}
        </h4>
        <span className="inline-flex items-center gap-1 text-xs text-slate-500">
          <Layers className="w-3.5 h-3.5" /> Explainability
        </span>
      </div>

      <div className="bg-slate-950 h-80 relative flex items-center justify-center overflow-hidden">
        {mode === "overlay" && safeBase && (
          <img
            src={safeBase}
            alt="Base MRI"
            className="max-h-full max-w-full object-contain"
          />
        )}
        {safeHeat ? (
          <img
            src={safeHeat}
            alt="Grad-CAM Heatmap"
            className={`max-h-full max-w-full object-contain ${
              mode === "overlay" && safeBase ? "absolute inset-0 m-auto mix-blend-screen" : ""
            }`}
            style={{ opacity: mode === "overlay" && safeBase ? opacity / 100 : 1 }}
          />
        ) : (
          <span className="text-xs text-slate-400">No heatmap available</span>
        )}
      </div>

      <div className="px-4 py-3 bg-slate-50 border-t border-slate-200 text-xs text-slate-600 flex items-center gap-3">
        <span className="whitespace-nowrap font-medium">Overlay Opacity</span>
        <input
          type="range"
          min="0"
          max="100"
          value={opacity}
          disabled={mode === "heatmap"}
          onChange={(e) => setOpacity(Number(e.target.value))}
          className="flex-1 accent-clinical-600 disabled:opacity-40"
        />
        <span className="w-9 text-right">{mode === "heatmap" ? "100%" : `${opacity}%`}</span>
      </div>
    </div>
  );
}
