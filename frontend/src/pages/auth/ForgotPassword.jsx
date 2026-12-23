import { useState } from "react";
import { Link } from "react-router-dom";
import { BrainCircuit, CheckCircle2, AlertCircle } from "lucide-react";
import { forgotPassword } from "../../services/authService";

export default function ForgotPassword() {
  const [email, setEmail] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);

  const handleSubmit = async (e) => {
    e.preventDefault();
    setError("");
    setResult(null);
    setLoading(true);
    try {
      const res = await forgotPassword(email.trim());
      setResult(res);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-[#f0f7ff] via-white to-[#e6f7f5] flex items-center justify-center p-4">
      <div className="w-full max-w-md bg-white rounded-2xl shadow-xl border border-slate-200 p-8 space-y-5">
        <div className="flex items-center gap-3">
          <div className="w-10 h-10 rounded-xl bg-[#0f2942] flex items-center justify-center text-white">
            <BrainCircuit className="w-5 h-5" />
          </div>
          <div>
            <h1 className="text-lg font-bold text-[#0f2942]">Forgot Password</h1>
            <p className="text-xs text-slate-500">Request a one-time reset token</p>
          </div>
        </div>

        {error && (
          <div className="rounded-xl bg-rose-50 border border-rose-200 text-rose-800 px-3.5 py-2.5 text-sm flex items-start gap-2">
            <AlertCircle className="w-4 h-4 mt-0.5 shrink-0" />
            <span>{error}</span>
          </div>
        )}

        {result && (
          <div className="rounded-xl bg-emerald-50 border border-emerald-200 text-emerald-900 px-3.5 py-3 text-sm space-y-2">
            <div className="flex items-start gap-2">
              <CheckCircle2 className="w-4 h-4 mt-0.5 shrink-0" />
              <span>{result.message}</span>
            </div>
            {result.dev_reset_token && (
              <div className="text-xs bg-white border border-emerald-200 rounded-lg p-2 break-all">
                <p className="font-semibold text-emerald-800">Development Reset Token:</p>
                <code>{result.dev_reset_token}</code>
                <div className="mt-2">
                  <Link
                    to={`/reset-password?token=${encodeURIComponent(result.dev_reset_token)}`}
                    className="font-semibold text-teal-700 hover:underline"
                  >
                    Proceed to Reset Password →
                  </Link>
                </div>
              </div>
            )}
          </div>
        )}

        <form onSubmit={handleSubmit} className="space-y-4">
          <div>
            <label className="block text-sm font-medium text-slate-700 mb-1.5">
              Registered Email Address
            </label>
            <input
              type="email"
              required
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              placeholder="name@hospital.org"
              className="w-full rounded-xl border border-slate-300 px-3.5 py-2.5 text-sm focus:outline-none focus:ring-2 focus:ring-teal-500"
            />
          </div>
          <button
            type="submit"
            disabled={loading}
            className="w-full rounded-xl bg-[#0f2942] hover:bg-[#153a5c] text-white font-semibold py-2.5 text-sm disabled:opacity-60"
          >
            {loading ? "Sending..." : "Request Reset Token"}
          </button>
        </form>

        <p className="text-center text-sm text-slate-600">
          <Link to="/login" className="text-teal-700 font-medium hover:underline">
            ← Back to Login
          </Link>
        </p>
      </div>
    </div>
  );
}
