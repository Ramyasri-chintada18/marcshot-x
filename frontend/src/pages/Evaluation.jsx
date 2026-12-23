import { useEffect, useState } from "react";
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  Legend,
} from "recharts";
import { Award, CheckCircle2, Target, Sparkles, Info } from "lucide-react";
import MetricsCard from "../components/MetricsCard";
import { getEvaluationMetrics } from "../services/api";

export default function Evaluation() {
  const [data, setData] = useState(null);
  const [error, setError] = useState("");

  useEffect(() => {
    getEvaluationMetrics()
      .then((res) => {
        setData(res);
        setError("");
      })
      .catch((err) => {
        setError(err.message || "Failed to load evaluation metrics.");
      });
  }, []);

  if (error) {
    return (
      <div className="bg-rose-50 border border-rose-200 rounded-xl p-6 text-sm text-rose-800">
        {error}
      </div>
    );
  }

  if (!data) {
    return (
      <div className="bg-white border border-slate-200 rounded-xl p-10 text-center text-sm text-slate-500">
        Loading evaluation results...
      </div>
    );
  }

  const icons = [Award, Target, CheckCircle2, Sparkles];
  const accents = ["blue", "emerald", "slate", "amber"];
  const modelMetrics = Array.isArray(data.modelMetrics) ? data.modelMetrics : [];
  const perClass = Array.isArray(data.perClass) ? data.perClass : [];
  const summaryQuality = Array.isArray(data.summaryQuality) ? data.summaryQuality : [];

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold text-slate-900">Evaluation Results</h2>
        <p className="text-sm text-slate-500 mt-1">
          Classification performance, per-class metrics, and AI summary quality evaluation.
        </p>
      </div>

      {!data.available && (
        <div className="bg-blue-50 border border-blue-200 rounded-xl p-4 flex items-start gap-2.5 text-sm text-blue-900">
          <Info className="w-4 h-4 mt-0.5 shrink-0" />
          <div>
            <p className="font-medium">No real held-out evaluation results available yet.</p>
            {data.message && <p className="text-xs mt-1 text-blue-800">{data.message}</p>}
          </div>
        </div>
      )}

      {/* Overall Model Metrics */}
      {modelMetrics.length > 0 && (
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          {modelMetrics.map((m, idx) => (
            <MetricsCard
              key={m.name}
              title={m.name}
              value={`${m.value}%`}
              subtitle={
                data.evaluatedImages
                  ? `Held-out test (${data.evaluatedImages} images)`
                  : "Held-out test benchmark"
              }
              icon={icons[idx % icons.length]}
              accent={accents[idx % accents.length]}
            />
          ))}
        </div>
      )}

      {/* Charts */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-white border border-slate-200 rounded-xl p-5 shadow-sm">
          <h3 className="text-base font-semibold text-slate-900 mb-4">
            Per-Class Model Performance (%)
          </h3>
          {perClass.length > 0 ? (
            <div className="h-72">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={perClass}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="label" tick={{ fontSize: 12 }} />
                  <YAxis domain={[0, 100]} tick={{ fontSize: 12 }} />
                  <Tooltip />
                  <Legend />
                  <Bar dataKey="precision" name="Precision" fill="#0284c7" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="recall" name="Recall" fill="#10b981" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="f1" name="F1-Score" fill="#f59e0b" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <p className="text-sm text-slate-500 py-12 text-center">
              Per-class metrics will appear after running <code>python -m evaluation.test_model</code>.
            </p>
          )}
        </div>

        <div className="bg-white border border-slate-200 rounded-xl p-5 shadow-sm">
          <h3 className="text-base font-semibold text-slate-900 mb-4">
            AI Summary Quality Scores (%)
          </h3>
          {summaryQuality.length > 0 ? (
            <div className="h-72">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={summaryQuality} layout="vertical" margin={{ left: 24 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis type="number" domain={[0, 100]} tick={{ fontSize: 12 }} />
                  <YAxis dataKey="metric" type="category" width={130} tick={{ fontSize: 12 }} />
                  <Tooltip />
                  <Bar dataKey="score" fill="#0ea5e9" radius={[0, 6, 6, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <p className="text-sm text-slate-500 py-12 text-center">
              No non-mock summary evaluations recorded yet.
            </p>
          )}
        </div>
      </div>

      {data.confusionMatrixUrl && (
        <div className="bg-white border border-slate-200 rounded-xl p-5 shadow-sm">
          <h3 className="text-base font-semibold text-slate-900 mb-4">
            Confusion Matrix
          </h3>
          <img
            src={data.confusionMatrixUrl}
            alt="Model confusion matrix"
            className="max-w-lg w-full rounded-lg border border-slate-200"
          />
        </div>
      )}

      {data.limitation && (
        <p className="text-xs text-slate-500 bg-slate-100 border border-slate-200 rounded-lg p-3">
          <strong>Dataset Limitation:</strong> {data.limitation}
        </p>
      )}
    </div>
  );
}
