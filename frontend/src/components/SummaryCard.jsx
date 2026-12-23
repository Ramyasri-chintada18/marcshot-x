import { Sparkles, ShieldCheck, AlertTriangle } from "lucide-react";

export default function SummaryCard({ scan }) {
  if (!scan) return null;

  const scorePct = ((scan.factualCheckScore ?? 0) * 100).toFixed(0);
  const isReliable = (scan.factualCheckScore ?? 0) >= 0.85;

  return (
    <div className="bg-white border border-slate-200 rounded-xl p-5 shadow-sm space-y-4">
      <div className="flex items-start justify-between gap-2">
        <div className="flex items-center gap-2">
          <Sparkles className="w-5 h-5 text-clinical-600" />
          <h3 className="text-base font-semibold text-slate-900">
            AI-Generated Clinical Summary
          </h3>
        </div>
        <span
          className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-full text-xs font-medium ${
            isReliable
              ? "bg-emerald-100 text-emerald-800"
              : "bg-amber-100 text-amber-800"
          }`}
        >
          {isReliable ? (
            <ShieldCheck className="w-3.5 h-3.5" />
          ) : (
            <AlertTriangle className="w-3.5 h-3.5" />
          )}
          Factual Check: {scorePct}%
        </span>
      </div>

      <p className="text-sm text-slate-700 leading-relaxed bg-slate-50 border border-slate-200 rounded-lg p-4">
        {scan.aiSummary}
      </p>

      <div className="flex flex-wrap gap-4 text-xs text-slate-500">
        <span>Scan ID: <strong className="text-slate-700">{scan.id}</strong></span>
        <span>Prediction: <strong className="text-slate-700">{scan.predictedClass}</strong></span>
        <span>Confidence: <strong className="text-slate-700">{(scan.confidence * 100).toFixed(1)}%</strong></span>
        <span>Uncertainty: <strong className="text-slate-700">{(scan.uncertainty * 100).toFixed(1)}%</strong></span>
      </div>
    </div>
  );
}
