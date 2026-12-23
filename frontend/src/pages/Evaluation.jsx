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
import { Award, CheckCircle2, Target, Sparkles } from "lucide-react";
import MetricsCard from "../components/MetricsCard";
import { getEvaluationMetrics } from "../services/api";

export default function Evaluation() {
  const [data, setData] = useState(null);

  useEffect(() => {
    getEvaluationMetrics().then(setData);
  }, []);

  if (!data) {
    return (
      <div className="bg-white border border-slate-200 rounded-xl p-10 text-center text-sm text-slate-500">
        Loading evaluation results...
      </div>
    );
  }

  const icons = [Award, Target, CheckCircle2, Sparkles];
  const accents = ["blue", "emerald", "slate", "amber"];

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold text-slate-900">Evaluation Results</h2>
        <p className="text-sm text-slate-500 mt-1">
          Classification performance, per-class metrics, and AI summary quality evaluation.
        </p>
      </div>

      {/* Overall Model Metrics */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        {data.modelMetrics.map((m, idx) => (
          <MetricsCard
            key={m.name}
            title={m.name}
            value={`${m.value}%`}
            subtitle="Validation benchmark"
            icon={icons[idx % icons.length]}
            accent={accents[idx % accents.length]}
          />
        ))}
      </div>

      {/* Charts */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-white border border-slate-200 rounded-xl p-5 shadow-sm">
          <h3 className="text-base font-semibold text-slate-900 mb-4">
            Per-Class Model Performance (%)
          </h3>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data.perClass}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="label" tick={{ fontSize: 12 }} />
                <YAxis domain={[70, 100]} tick={{ fontSize: 12 }} />
                <Tooltip />
                <Legend />
                <Bar dataKey="precision" name="Precision" fill="#0284c7" radius={[4, 4, 0, 0]} />
                <Bar dataKey="recall" name="Recall" fill="#10b981" radius={[4, 4, 0, 0]} />
                <Bar dataKey="f1" name="F1-Score" fill="#f59e0b" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="bg-white border border-slate-200 rounded-xl p-5 shadow-sm">
          <h3 className="text-base font-semibold text-slate-900 mb-4">
            AI Summary Quality Scores (%)
          </h3>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data.summaryQuality} layout="vertical" margin={{ left: 24 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis type="number" domain={[0, 100]} tick={{ fontSize: 12 }} />
                <YAxis dataKey="metric" type="category" width={115} tick={{ fontSize: 12 }} />
                <Tooltip />
                <Bar dataKey="score" fill="#0ea5e9" radius={[0, 6, 6, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>
    </div>
  );
}
