import { useCallback, useEffect, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  FileCheck2,
  RefreshCw,
  Send,
  ShieldAlert,
  Sparkles,
  Scale,
  Stethoscope,
  XCircle,
} from "lucide-react";
import {
  approveExamReport,
  evaluateExamSummary,
  generateExamSummary,
  getExaminationDetail,
  publishExamReport,
  reviseExamSummary,
  runExaminationAnalysis,
  submitExamReview,
} from "../../services/examinationService";

export default function ExaminationWorkspace({ scanId, onRefreshList }) {
  const [detail, setDetail] = useState(null);
  const [loading, setLoading] = useState(false);
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const [message, setMessage] = useState("");
  const [form, setForm] = useState({
    observations: "",
    reviewed_findings: "",
    impression: "",
    recommendations: "",
    follow_up_instructions: "",
  });

  const loadDetail = useCallback(async () => {
    if (!scanId) return;
    setLoading(true);
    setError("");
    try {
      const data = await getExaminationDetail(scanId);
      setDetail(data);
      const lastRev = data?.reviews?.[0];
      if (lastRev) {
        setForm({
          observations: lastRev.observations || "",
          reviewed_findings: lastRev.corrected_summary || "",
          impression: lastRev.impression || "",
          recommendations: lastRev.recommendations || "",
          follow_up_instructions: lastRev.follow_up_instructions || "",
        });
      }
    } catch (err) {
      setError(err.message || "Unable to load examination workspace.");
    } finally {
      setLoading(false);
    }
  }, [scanId]);

  useEffect(() => {
    loadDetail();
  }, [loadDetail]);

  const runAction = async (key, fn, okMsg) => {
    setBusy(key);
    setError("");
    setMessage("");
    try {
      const res = await fn();
      setMessage(res?.warning || okMsg);
      await loadDetail();
      if (onRefreshList) onRefreshList();
    } catch (err) {
      setError(err.message || "Action failed.");
    } finally {
      setBusy("");
    }
  };

  if (!scanId) {
    return (
      <div className="bg-white border border-dashed border-slate-300 rounded-xl p-8 text-center text-sm text-slate-500">
        Select an examination from Scans or Dashboard to open the 4-section review workspace.
      </div>
    );
  }

  const exam = detail?.examination;
  const summary = detail?.summary;
  const ev = detail?.evaluation;
  const pub = detail?.published_report;
  const isMockOrReReview = Boolean(exam?.is_mock || exam?.re_review_required);

  return (
    <div className="space-y-5">
      {loading && (
        <p className="text-xs text-slate-500">Loading examination workspace...</p>
      )}

      {isMockOrReReview && (
        <div className="rounded-xl bg-amber-50 border border-amber-300 p-4 text-sm text-amber-950 flex items-start gap-3">
          <ShieldAlert className="w-5 h-5 shrink-0 mt-0.5 text-amber-600" />
          <div className="flex-1">
            <p className="font-bold">RE_REVIEW_REQUIRED — Legacy Mock AI Record</p>
            <p className="text-xs text-amber-900 mt-1">
              This record relied on prototype mock output and cannot be approved or published to
              the Patient Dashboard. Re-run real inference once trained weights and Groq API keys
              are active.
            </p>
          </div>
          <button
            onClick={() =>
              runAction("analyze", () => runExaminationAnalysis(scanId), "Full real AI pipeline executed.")
            }
            disabled={Boolean(busy)}
            className="px-3 py-1.5 rounded-lg bg-amber-700 text-white text-xs font-semibold hover:bg-amber-800 disabled:opacity-50"
          >
            {busy === "analyze" ? "Running..." : "Re-run Real Pipeline"}
          </button>
        </div>
      )}

      {error && (
        <div className="rounded-xl bg-rose-50 border border-rose-200 px-4 py-2.5 text-xs text-rose-800 flex items-center gap-2">
          <AlertTriangle className="w-4 h-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}
      {message && (
        <div className="rounded-xl bg-emerald-50 border border-emerald-200 px-4 py-2.5 text-xs text-emerald-800 flex items-center gap-2">
          <CheckCircle2 className="w-4 h-4 shrink-0" />
          <span>{message}</span>
        </div>
      )}

      {exam && (
        <div className="grid grid-cols-1 xl:grid-cols-2 gap-5">
          {/* Section 1: MRI Classification & Grad-CAM */}
          <div className="bg-white border border-slate-200 rounded-xl p-5 shadow-sm space-y-3">
            <div className="flex items-center justify-between gap-2">
              <h3 className="text-base font-bold text-[#0f2942] flex items-center gap-2">
                <Stethoscope className="w-4 h-4 text-teal-600" /> 1. MRI Classification
              </h3>
              <span className="text-[11px] font-mono px-2 py-0.5 rounded bg-slate-100 text-slate-700">
                {exam.workflow_status}
              </span>
            </div>
            <div className="grid grid-cols-2 gap-3 text-xs">
              <div>
                <p className="text-slate-500">Model Version</p>
                <p className="font-semibold text-slate-900">{exam.model_version}</p>
              </div>
              <div>
                <p className="text-slate-500">Predicted Class</p>
                <p className="font-semibold capitalize text-slate-900">{exam.predicted_class}</p>
              </div>
              <div>
                <p className="text-slate-500">Combined Tumor Score</p>
                <p className="font-semibold text-slate-900">
                  {(Number(exam.tumor_score || 0) * 100).toFixed(1)}%
                </p>
              </div>
              <div>
                <p className="text-slate-500">Abnormality Flag</p>
                <p className={`font-semibold ${exam.flagged ? "text-amber-700" : "text-emerald-700"}`}>
                  {exam.flagged ? "Flagged for Review" : "Not Flagged"}
                </p>
              </div>
            </div>
            <div className="grid grid-cols-2 gap-2 text-[11px]">
              {Object.entries(exam.class_scores || {}).map(([cls, score]) => (
                <div key={cls} className="bg-slate-50 border border-slate-200 rounded-lg px-2.5 py-1.5 flex justify-between">
                  <span className="capitalize text-slate-600">{cls}</span>
                  <span className="font-mono font-semibold text-slate-900">
                    {(Number(score) * 100).toFixed(1)}%
                  </span>
                </div>
              ))}
            </div>
            {exam.heatmap_disclaimer && (
              <p className="text-[11px] text-slate-400 italic">{exam.heatmap_disclaimer}</p>
            )}
          </div>

          {/* Section 2: Groq-Generated Summary */}
          <div className="bg-white border border-slate-200 rounded-xl p-5 shadow-sm space-y-3">
            <div className="flex items-center justify-between gap-2">
              <h3 className="text-base font-bold text-[#0f2942] flex items-center gap-2">
                <Sparkles className="w-4 h-4 text-teal-600" /> 2. Groq Summary Generator (LLM 1)
              </h3>
              <button
                onClick={() =>
                  runAction(
                    "gen",
                    () => generateExamSummary(scanId),
                    "Groq preliminary summary generated."
                  )
                }
                disabled={Boolean(busy)}
                className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-[#0f2942] text-white text-xs font-medium hover:bg-[#153a5c] disabled:opacity-50"
              >
                <RefreshCw className={`w-3 h-3 ${busy === "gen" ? "animate-spin" : ""}`} />
                {summary ? "Regenerate" : "Generate"}
              </button>
            </div>
            {summary ? (
              <div className="space-y-2 text-xs">
                <div className="flex flex-wrap gap-2 text-[11px] text-slate-600">
                  <span>Provider: <strong>{summary.provider}</strong></span>
                  <span>Model: <strong className="font-mono">{summary.model_name}</strong></span>
                  <span>v{summary.summary_version}</span>
                  <span className="px-1.5 py-0.5 rounded bg-slate-100 font-semibold">
                    {summary.output_source}
                  </span>
                  <span className="capitalize">Status: {summary.generation_status}</span>
                </div>
                {summary.generated_summary ? (
                  <p className="bg-slate-50 border border-slate-200 rounded-xl p-3 text-slate-800 whitespace-pre-wrap leading-relaxed">
                    {summary.generated_summary}
                  </p>
                ) : (
                  <p className="text-rose-700 bg-rose-50 border border-rose-200 rounded-lg p-2.5">
                    Generation failed: {summary.error_message || "No summary returned."}
                  </p>
                )}
              </div>
            ) : (
              <p className="text-xs text-slate-500">No summary generated yet.</p>
            )}
          </div>

          {/* Section 3: Independent LLM Judge */}
          <div className="bg-white border border-slate-200 rounded-xl p-5 shadow-sm space-y-3">
            <div className="flex items-center justify-between gap-2">
              <h3 className="text-base font-bold text-[#0f2942] flex items-center gap-2">
                <Scale className="w-4 h-4 text-teal-600" /> 3. Independent LLM Judge (LLM 2)
              </h3>
              <button
                onClick={() =>
                  runAction(
                    "eval",
                    () => evaluateExamSummary(scanId),
                    "Independent LLM Judge evaluation completed."
                  )
                }
                disabled={Boolean(busy) || !summary}
                className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg border border-slate-300 bg-white text-slate-800 text-xs font-medium hover:bg-slate-50 disabled:opacity-50"
              >
                <RefreshCw className={`w-3 h-3 ${busy === "eval" ? "animate-spin" : ""}`} />
                Re-evaluate
              </button>
            </div>
            {ev ? (
              <div className="space-y-2.5 text-xs">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="text-slate-600">
                    Judge Model: <strong className="font-mono">{ev.judge_model}</strong>
                  </span>
                  <span
                    className={`px-2 py-0.5 rounded-full font-semibold ${
                      ev.quality_gate_status === "READY_FOR_RADIOLOGIST_REVIEW"
                        ? "bg-emerald-100 text-emerald-800"
                        : "bg-amber-100 text-amber-800"
                    }`}
                  >
                    {ev.quality_gate_status} · {ev.total_score}/25
                  </span>
                </div>
                <div className="grid grid-cols-5 gap-1.5 text-center text-[11px]">
                  {[
                    ["Accuracy", ev.accuracy],
                    ["Complete", ev.completeness],
                    ["No Halluc.", ev.no_invented_findings],
                    ["Clarity", ev.clarity],
                    ["Cautious", ev.cautious_wording],
                  ].map(([lbl, val]) => (
                    <div key={lbl} className="bg-slate-50 border border-slate-200 rounded-lg py-1.5">
                      <p className="text-slate-500">{lbl}</p>
                      <p className="font-bold text-[#0f2942]">{val}/5</p>
                    </div>
                  ))}
                </div>
                <p className="text-slate-700 bg-slate-50 border border-slate-200 rounded-lg p-2.5">
                  {ev.evaluation_explanation}
                </p>
                {(ev.factual_errors?.length > 0 || ev.hallucination_warnings?.length > 0) && (
                  <div className="bg-rose-50 border border-rose-200 rounded-lg p-2.5 text-rose-800 space-y-1">
                    {ev.factual_errors?.map((f, i) => (
                      <p key={`fe-${i}`}>• Factual error: {f}</p>
                    ))}
                    {ev.hallucination_warnings?.map((w, i) => (
                      <p key={`hw-${i}`}>• Warning: {w}</p>
                    ))}
                  </div>
                )}
              </div>
            ) : (
              <p className="text-xs text-slate-500">
                No independent judge evaluation recorded yet.
              </p>
            )}
          </div>

          {/* Section 4: Radiologist Review & Publish */}
          <div className="bg-white border border-slate-200 rounded-xl p-5 shadow-sm space-y-3">
            <h3 className="text-base font-bold text-[#0f2942] flex items-center gap-2">
              <FileCheck2 className="w-4 h-4 text-teal-600" /> 4. Radiologist Review & Publication
            </h3>
            {pub && (
              <div className="text-xs bg-emerald-50 border border-emerald-200 rounded-lg p-2.5 text-emerald-900">
                Published Report <strong>{pub.report_id}</strong> (v{pub.report_version}) —{" "}
                {pub.report_source}
              </div>
            )}
            <div className="space-y-2.5 text-xs">
              <textarea
                rows={2}
                placeholder="Radiologist observations..."
                value={form.observations}
                onChange={(e) => setForm((p) => ({ ...p, observations: e.target.value }))}
                className="w-full rounded-lg border border-slate-300 px-3 py-2"
              />
              <textarea
                rows={3}
                placeholder="Reviewed findings (published to patient after approval)..."
                value={form.reviewed_findings}
                onChange={(e) => setForm((p) => ({ ...p, reviewed_findings: e.target.value }))}
                className="w-full rounded-lg border border-slate-300 px-3 py-2"
              />
              <input
                type="text"
                placeholder="Impression..."
                value={form.impression}
                onChange={(e) => setForm((p) => ({ ...p, impression: e.target.value }))}
                className="w-full rounded-lg border border-slate-300 px-3 py-2"
              />
              <input
                type="text"
                placeholder="Recommendations..."
                value={form.recommendations}
                onChange={(e) => setForm((p) => ({ ...p, recommendations: e.target.value }))}
                className="w-full rounded-lg border border-slate-300 px-3 py-2"
              />
              <input
                type="text"
                placeholder="Follow-up instructions..."
                value={form.follow_up_instructions}
                onChange={(e) =>
                  setForm((p) => ({ ...p, follow_up_instructions: e.target.value }))
                }
                className="w-full rounded-lg border border-slate-300 px-3 py-2"
              />
            </div>

            <div className="flex flex-wrap gap-2 pt-1">
              <button
                onClick={() =>
                  runAction(
                    "draft",
                    () => submitExamReview(scanId, { decision: "draft", ...form }),
                    "Draft saved."
                  )
                }
                disabled={Boolean(busy)}
                className="px-3 py-1.5 rounded-lg border border-slate-300 text-xs font-medium hover:bg-slate-50"
              >
                Save Draft
              </button>
              <button
                onClick={() =>
                  runAction(
                    "revise",
                    () => reviseExamSummary(scanId, form.observations ? [form.observations] : null),
                    "AI revision flow completed."
                  )
                }
                disabled={Boolean(busy)}
                className="px-3 py-1.5 rounded-lg bg-sky-600 text-white text-xs font-medium hover:bg-sky-700"
              >
                Request AI Revision
              </button>
              <button
                onClick={() =>
                  runAction(
                    "reject",
                    () => submitExamReview(scanId, { decision: "reject_summary", ...form }),
                    "AI summary rejected."
                  )
                }
                disabled={Boolean(busy)}
                className="inline-flex items-center gap-1 px-3 py-1.5 rounded-lg bg-rose-600 text-white text-xs font-medium hover:bg-rose-700"
              >
                <XCircle className="w-3.5 h-3.5" /> Reject AI Summary
              </button>
              <button
                onClick={() =>
                  runAction(
                    "approve",
                    () => approveExamReport(scanId, form),
                    "Examination approved."
                  )
                }
                disabled={Boolean(busy) || isMockOrReReview}
                className="inline-flex items-center gap-1 px-3 py-1.5 rounded-lg bg-[#0f2942] text-white text-xs font-medium hover:bg-[#153a5c] disabled:opacity-40"
              >
                <CheckCircle2 className="w-3.5 h-3.5" /> Approve Report
              </button>
              <button
                onClick={() =>
                  runAction(
                    "publish",
                    () => publishExamReport(scanId, form),
                    "Approved report published to Patient Dashboard."
                  )
                }
                disabled={Boolean(busy) || isMockOrReReview}
                className="inline-flex items-center gap-1 px-3 py-1.5 rounded-lg bg-teal-600 text-white text-xs font-semibold hover:bg-teal-700 disabled:opacity-40"
              >
                <Send className="w-3.5 h-3.5" /> Publish Report
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
