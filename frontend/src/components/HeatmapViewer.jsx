import { useEffect, useState } from "react";
import { Layers } from "lucide-react";

export default function HeatmapViewer({
  imageUrl,
  heatmapUrl,
  mode = "overlay",
}) {
  const [opacity, setOpacity] = useState(55);
  const [baseError, setBaseError] = useState(false);
  const [heatmapError, setHeatmapError] = useState(false);

  useEffect(() => {
    setBaseError(false);
  }, [imageUrl]);

  useEffect(() => {
    setHeatmapError(false);
  }, [heatmapUrl]);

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
        {mode === "overlay" && imageUrl && !baseError && (
          <img
            src={imageUrl}
            alt="Base MRI"
            onError={() => setBaseError(true)}
            className="max-h-full max-w-full object-contain"
          />
        )}
        {heatmapUrl && !heatmapError ? (
          <img
            src={heatmapUrl}
            alt="Grad-CAM Heatmap"
            onError={() => setHeatmapError(true)}
            className={`max-h-full max-w-full object-contain ${
              mode === "overlay" && imageUrl && !baseError
                ? "absolute inset-0 m-auto mix-blend-screen"
                : ""
            }`}
            style={{ opacity: mode === "overlay" ? opacity / 100 : 1 }}
          />
        ) : (
          <p className="text-xs text-slate-400 px-6 text-center">
            Grad-CAM attention heatmap is not available for this analysis yet.
          </p>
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
