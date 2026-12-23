import { AlertTriangle, ShieldCheck } from "lucide-react";
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  Cell,
} from "recharts";

export default function PredictionCard({ scan }) {
  if (!scan) return null;

  return (
    <div className="bg-white border border-slate-200 rounded-xl p-5 shadow-sm space-y-4">
      <div className="flex items-start justify-between gap-2">
        <div>
          <p className="text-xs font-medium uppercase tracking-wider text-slate-400">
            AI Prediction
          </p>
          <h3 className="text-xl font-bold text-slate-900 mt-0.5">
            {scan.predictedClass}
          </h3>
        </div>
        {scan.flagged ? (
          <span className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full text-xs font-semibold bg-amber-100 text-amber-800">
            <AlertTriangle className="w-3.5 h-3.5" /> Flagged
          </span>
        ) : (
          <span className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full text-xs font-semibold bg-emerald-100 text-emerald-800">
            <ShieldCheck className="w-3.5 h-3.5" /> High Confidence
          </span>
        )}
      </div>

      <div className="grid grid-cols-2 gap-3">
        <div className="rounded-lg bg-slate-50 border border-slate-200 p-3">
          <p className="text-xs text-slate-500">Confidence Score</p>
          <p className="text-lg font-bold text-slate-900 mt-0.5">
            {(scan.confidence * 100).toFixed(1)}%
          </p>
        </div>
        <div className="rounded-lg bg-slate-50 border border-slate-200 p-3">
          <p className="text-xs text-slate-500">Uncertainty</p>
          <p className={`text-lg font-bold mt-0.5 ${scan.uncertainty > 0.25 ? "text-amber-600" : "text-emerald-600"}`}>
            {(scan.uncertainty * 100).toFixed(1)}%
          </p>
        </div>
      </div>

      <div>
        <p className="text-xs font-semibold text-slate-600 mb-2">Class Probabilities (%)</p>
        <div className="h-48">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={scan.probabilities} layout="vertical" margin={{ left: 12 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis type="number" domain={[0, 100]} tick={{ fontSize: 11 }} />
              <YAxis dataKey="label" type="category" width={78} tick={{ fontSize: 11 }} />
              <Tooltip />
              <Bar dataKey="value" radius={[0, 6, 6, 0]}>
                {scan.probabilities.map((entry) => (
                  <Cell
                    key={entry.label}
                    fill={entry.label === scan.predictedClass ? "#0284c7" : "#cbd5e1"}
                  />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  );
}
