import { useEffect, useState } from "react";
import { ZoomIn, ZoomOut, RotateCcw, SunMedium, Contrast } from "lucide-react";
import api from "../services/api";

function useAuthenticatedImageUrl(rawUrl) {
  const [resolved, setResolved] = useState(null);

  useEffect(() => {
    if (!rawUrl) {
      setResolved(null);
      return;
    }
    const isProtectedApi =
      rawUrl.includes("/api/v1/images/") ||
      rawUrl.includes("/api/v1/heatmaps/") ||
      rawUrl.includes("/api/v1/patients/uploads/");

    if (!isProtectedApi) {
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

export default function MRIViewer({ imageUrl, title = "Original MRI" }) {
  const [zoom, setZoom] = useState(1);
  const [brightness, setBrightness] = useState(100);
  const [contrast, setContrast] = useState(100);
  const safeSrc = useAuthenticatedImageUrl(imageUrl);

  const reset = () => {
    setZoom(1);
    setBrightness(100);
    setContrast(100);
  };

  return (
    <div className="bg-white border border-slate-200 rounded-xl overflow-hidden shadow-sm flex flex-col">
      <div className="px-4 py-3 border-b border-slate-200 flex items-center justify-between">
        <h4 className="text-sm font-semibold text-slate-900">{title}</h4>
        <div className="flex items-center gap-1">
          <button
            onClick={() => setZoom((z) => Math.min(2.5, +(z + 0.2).toFixed(1)))}
            className="p-1.5 rounded-md hover:bg-slate-100 text-slate-600"
            title="Zoom in"
          >
            <ZoomIn className="w-4 h-4" />
          </button>
          <button
            onClick={() => setZoom((z) => Math.max(0.6, +(z - 0.2).toFixed(1)))}
            className="p-1.5 rounded-md hover:bg-slate-100 text-slate-600"
            title="Zoom out"
          >
            <ZoomOut className="w-4 h-4" />
          </button>
          <button
            onClick={reset}
            className="p-1.5 rounded-md hover:bg-slate-100 text-slate-600"
            title="Reset view"
          >
            <RotateCcw className="w-4 h-4" />
          </button>
        </div>
      </div>

      <div className="bg-slate-950 h-80 flex items-center justify-center overflow-hidden">
        {safeSrc ? (
          <img
            src={safeSrc}
            alt={title}
            className="max-h-full max-w-full object-contain transition-transform duration-150 select-none"
            style={{
              transform: `scale(${zoom})`,
              filter: `brightness(${brightness}%) contrast(${contrast}%)`,
            }}
          />
        ) : (
          <span className="text-xs text-slate-400">No MRI image preview available</span>
        )}
      </div>

      <div className="px-4 py-3 bg-slate-50 border-t border-slate-200 space-y-2 text-xs text-slate-600">
        <label className="flex items-center gap-2 min-w-0">
          <SunMedium className="w-3.5 h-3.5 shrink-0" />
          <span className="w-16 shrink-0">Brightness</span>
          <input
            type="range"
            min="50"
            max="180"
            value={brightness}
            onChange={(e) => setBrightness(Number(e.target.value))}
            className="flex-1 min-w-0 accent-clinical-600"
          />
          <span className="w-10 text-right shrink-0">{brightness}%</span>
        </label>
        <label className="flex items-center gap-2 min-w-0">
          <Contrast className="w-3.5 h-3.5 shrink-0" />
          <span className="w-16 shrink-0">Contrast</span>
          <input
            type="range"
            min="50"
            max="180"
            value={contrast}
            onChange={(e) => setContrast(Number(e.target.value))}
            className="flex-1 min-w-0 accent-clinical-600"
          />
          <span className="w-10 text-right shrink-0">{contrast}%</span>
        </label>
      </div>
    </div>
  );
}
