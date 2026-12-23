import { useEffect, useState } from "react";
import { ZoomIn, ZoomOut, RotateCcw, SunMedium, Contrast } from "lucide-react";

export default function MRIViewer({ imageUrl, title = "Original MRI" }) {
  const [zoom, setZoom] = useState(1);
  const [brightness, setBrightness] = useState(100);
  const [contrast, setContrast] = useState(100);
  const [imgError, setImgError] = useState(false);

  useEffect(() => {
    setImgError(false);
  }, [imageUrl]);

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
        {imageUrl && !imgError ? (
          <img
            src={imageUrl}
            alt={title}
            onError={() => setImgError(true)}
            className="max-h-full max-w-full object-contain transition-transform duration-150 select-none"
            style={{
              transform: `scale(${zoom})`,
              filter: `brightness(${brightness}%) contrast(${contrast}%)`,
            }}
          />
        ) : (
          <p className="text-xs text-slate-400 px-6 text-center">
            Original MRI image file is not available in the dataset directory yet.
          </p>
        )}
      </div>

      <div className="px-4 py-3 bg-slate-50 border-t border-slate-200 grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs text-slate-600">
        <label className="flex items-center gap-2">
          <SunMedium className="w-3.5 h-3.5 shrink-0" />
          <span className="w-16">Brightness</span>
          <input
            type="range"
            min="50"
            max="180"
            value={brightness}
            onChange={(e) => setBrightness(Number(e.target.value))}
            className="flex-1 accent-clinical-600"
          />
          <span className="w-9 text-right">{brightness}%</span>
        </label>
        <label className="flex items-center gap-2">
          <Contrast className="w-3.5 h-3.5 shrink-0" />
          <span className="w-16">Contrast</span>
          <input
            type="range"
            min="50"
            max="180"
            value={contrast}
            onChange={(e) => setContrast(Number(e.target.value))}
            className="flex-1 accent-clinical-600"
          />
          <span className="w-9 text-right">{contrast}%</span>
        </label>
      </div>
    </div>
  );
}
