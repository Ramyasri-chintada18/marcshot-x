import { useEffect, useState } from "react";
import {
  CheckCircle2,
  XCircle,
  Flag,
  Save,
  PencilLine,
} from "lucide-react";
import SummaryCard from "../components/SummaryCard";
import { updateScanReview } from "../services/api";

export default function SummaryReview({ scan, onUpdateScan }) {
  const [editedSummary, setEditedSummary] = useState("");
  const [notes, setNotes] = useState("");
  const [saving, setSaving] = useState(false);
  const [feedback, setFeedback] = useState("");
  const [saveError, setSaveError] = useState("");

  useEffect(() => {
    if (scan) {
      setEditedSummary(scan.aiSummary || "");
      setNotes(scan.radiologistNotes || "");
      setFeedback("");
      setSaveError("");
    }
  }, [scan]);

  if (!scan) {
    return (
      <div className="bg-white border border-slate-200 rounded-xl p-10 text-center text-sm text-slate-500">
        No MRI scan selected. Please select a scan to review its clinical summary.
      </div>
    );
  }

  const submitReview = async (status, flagged = scan.flagged, label = "Changes saved") => {
    setSaving(true);
    setFeedback("");
    setSaveError("");
    const payload = {
      aiSummary: editedSummary,
      radiologistNotes: notes,
      status,
      flagged,
    };
    try {
      const updated = await updateScanReview(scan.id, payload);
      onUpdateScan?.(updated);
      setFeedback(`${label} (${updated.status})`);
    } catch (err) {
      setSaveError(err.message || "Failed to save review to backend.");
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="space-y-6 max-w-4xl">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
        <div>
          <h2 className="text-2xl font-bold text-slate-900">
            Summary Review & Approval — {scan.id}
          </h2>
          <p className="text-sm text-slate-500 mt-1">
            Review, edit, add clinical notes, and approve or reject the AI-generated summary.
          </p>
        </div>
        <span
          className={`self-start inline-flex px-3 py-1 rounded-full text-xs font-semibold ${
            scan.status === "Approved"
              ? "bg-emerald-100 text-emerald-800"
              : scan.status === "Rejected"
              ? "bg-rose-100 text-rose-800"
              : "bg-slate-200 text-slate-700"
          }`}
        >
          Status: {scan.status}
        </span>
      </div>

      <SummaryCard scan={scan} />

      {/* Edit & Notes Form */}
      <div className="bg-white border border-slate-200 rounded-xl p-5 shadow-sm space-y-4">
        <div className="flex items-center gap-2">
          <PencilLine className="w-4 h-4 text-slate-600" />
          <h3 className="text-base font-semibold text-slate-900">
            Radiologist Edit & Clinical Notes
          </h3>
        </div>

        <div>
          <label className="block text-xs font-medium text-slate-600 mb-1.5">
            Editable Clinical Summary
          </label>
          <textarea
            rows={4}
            value={editedSummary}
            onChange={(e) => setEditedSummary(e.target.value)}
            className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm text-slate-800 focus:outline-none focus:ring-2 focus:ring-clinical-500"
          />
        </div>

        <div>
          <label className="block text-xs font-medium text-slate-600 mb-1.5">
            Radiologist Notes / Impressions
          </label>
          <textarea
            rows={3}
            value={notes}
            onChange={(e) => setNotes(e.target.value)}
            placeholder="Add follow-up recommendations, measurement notes, or corrections..."
            className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm text-slate-800 focus:outline-none focus:ring-2 focus:ring-clinical-500"
          />
        </div>

        {saveError && (
          <p className="text-xs font-medium text-rose-700 bg-rose-50 border border-rose-200 rounded-lg px-3 py-2">
            {saveError}
          </p>
        )}

        {feedback && (
          <p className="text-xs font-medium text-emerald-700 bg-emerald-50 border border-emerald-200 rounded-lg px-3 py-2">
            {feedback}
          </p>
        )}

        <div className="flex flex-wrap items-center gap-2.5 pt-2">
          <button
            disabled={saving}
            onClick={() => submitReview("Approved", false, "Summary approved")}
            className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-emerald-600 text-white text-sm font-medium hover:bg-emerald-700 disabled:opacity-50"
          >
            <CheckCircle2 className="w-4 h-4" /> Approve
          </button>
          <button
            disabled={saving}
            onClick={() => submitReview(scan.status, scan.flagged, "Draft saved")}
            className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-clinical-600 text-white text-sm font-medium hover:bg-clinical-700 disabled:opacity-50"
          >
            <Save className="w-4 h-4" /> Save Edit
          </button>
          <button
            disabled={saving}
            onClick={() => submitReview("Pending", true, "Flagged for re-check")}
            className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-amber-500 text-white text-sm font-medium hover:bg-amber-600 disabled:opacity-50"
          >
            <Flag className="w-4 h-4" /> Flag for Re-check
          </button>
          <button
            disabled={saving}
            onClick={() => submitReview("Rejected", true, "Summary rejected")}
            className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-rose-600 text-white text-sm font-medium hover:bg-rose-700 disabled:opacity-50"
          >
            <XCircle className="w-4 h-4" /> Reject
          </button>
        </div>
      </div>
    </div>
  );
}
