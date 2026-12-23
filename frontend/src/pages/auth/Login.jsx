import { useState } from "react";
import { Link, useLocation, useNavigate } from "react-router-dom";
import {
  BrainCircuit,
  Eye,
  EyeOff,
  Lock,
  Mail,
  ShieldCheck,
  AlertCircle,
  CheckCircle2,
} from "lucide-react";
import RoleDropdown from "../../components/auth/RoleDropdown";
import { getDashboardPathForRole, useAuth } from "../../context/AuthContext";

const LOGIN_ROLE_OPTIONS = [
  { value: "doctor", label: "Doctor" },
  { value: "patient", label: "Patient" },
];

export default function Login() {
  const navigate = useNavigate();
  const location = useLocation();
  const { login } = useAuth();

  const [role, setRole] = useState("doctor");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [rememberMe, setRememberMe] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const successMessage = location.state?.successMessage || "";

  const handleRoleChange = (newRole) => {
    setRole(newRole);
    setError("");
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    setError("");
    setLoading(true);
    try {
      const payload = {
        role,
        identifier: email.trim(),
        email: email.includes("@") ? email.trim() : null,
        password,
        remember_me: rememberMe,
      };
      const user = await login(payload);
      navigate(getDashboardPathForRole(user.role), { replace: true });
    } catch (err) {
      setError(err.message || "Invalid login credentials.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-[#f0f7ff] via-white to-[#e6f7f5] flex items-center justify-center p-4">
      <div className="w-full max-w-5xl grid grid-cols-1 lg:grid-cols-2 bg-white rounded-2xl shadow-xl border border-slate-200 overflow-hidden">
        {/* Left Branding Panel */}
        <div className="bg-[#0f2942] text-white p-8 lg:p-10 flex flex-col justify-between">
          <div className="space-y-6">
            <div className="flex items-center gap-3">
              <div className="w-11 h-11 rounded-xl bg-teal-500 flex items-center justify-center shadow-md">
                <BrainCircuit className="w-6 h-6 text-white" />
              </div>
              <div>
                <h1 className="text-xl font-bold tracking-tight">NeuroAssist AI</h1>
                <p className="text-xs text-sky-200">Multi-Hospital Brain MRI Platform</p>
              </div>
            </div>

            <div className="space-y-3 pt-4">
              <h2 className="text-2xl lg:text-3xl font-bold leading-tight">
                Secure, role-based access for hospitals, doctors, and patients.
              </h2>
              <p className="text-sm text-sky-100/80 leading-relaxed">
                AI-assisted brain MRI screening with Grad-CAM explainability, preliminary clinical
                summaries, hospital-isolated review workflows, and patient-controlled consents.
              </p>
            </div>
          </div>

          <div className="mt-8 space-y-3 border-t border-white/15 pt-6 text-xs text-sky-100/80">
            <div className="flex items-center gap-2">
              <ShieldCheck className="w-4 h-4 text-teal-400 shrink-0" />
              <span>Argon2id password hashing · Short-lived JWT · HttpOnly refresh sessions</span>
            </div>
            <p className="text-[11px] text-sky-200/60">
              Research prototype only — uses demo hospitals and organizer-provided MRI dataset. Not
              a clinically validated medical device.
            </p>
          </div>
        </div>

        {/* Right Login Form */}
        <div className="p-8 lg:p-10 flex flex-col justify-center">
          <div className="mb-6">
            <h2 className="text-2xl font-bold text-[#0f2942]">Sign in to your account</h2>
            <p className="text-sm text-slate-500 mt-1">
              Select your role and enter your registered credentials.
            </p>
          </div>

          {successMessage && (
            <div className="mb-4 rounded-xl bg-emerald-50 border border-emerald-200 text-emerald-800 px-4 py-3 text-sm flex items-start gap-2">
              <CheckCircle2 className="w-4 h-4 mt-0.5 shrink-0" />
              <span>{successMessage}</span>
            </div>
          )}

          {error && (
            <div
              role="alert"
              className="mb-4 rounded-xl bg-rose-50 border border-rose-200 text-rose-800 px-4 py-3 text-sm flex items-start gap-2"
            >
              <AlertCircle className="w-4 h-4 mt-0.5 shrink-0" />
              <span>{error}</span>
            </div>
          )}

          <form onSubmit={handleSubmit} className="space-y-4">
            <RoleDropdown
              id="login-role"
              label="Login As"
              value={role}
              onChange={handleRoleChange}
              options={LOGIN_ROLE_OPTIONS}
            />

            <div>
              <label htmlFor="login-email" className="block text-sm font-medium text-slate-700 mb-1.5">
                {role === "patient" ? "Email Address or Mobile Number" : "Email Address"}{" "}
                <span className="text-rose-500">*</span>
              </label>
              <div className="relative">
                <Mail className="w-4 h-4 text-slate-400 absolute left-3.5 top-1/2 -translate-y-1/2" />
                <input
                  id="login-email"
                  type={role === "patient" ? "text" : "email"}
                  required
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  placeholder={
                    role === "patient"
                      ? "name@example.com or +919876543210"
                      : "name@hospital.org"
                  }
                  autoComplete="username"
                  className="w-full rounded-xl border border-slate-300 pl-10 pr-3.5 py-2.5 text-sm text-slate-900 focus:outline-none focus:ring-2 focus:ring-teal-500 focus:border-teal-500"
                />
              </div>
            </div>

            <div>
              <label htmlFor="login-password" className="block text-sm font-medium text-slate-700 mb-1.5">
                Password <span className="text-rose-500">*</span>
              </label>
              <div className="relative">
                <Lock className="w-4 h-4 text-slate-400 absolute left-3.5 top-1/2 -translate-y-1/2" />
                <input
                  id="login-password"
                  type={showPassword ? "text" : "password"}
                  required
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  placeholder="Enter your password"
                  autoComplete="current-password"
                  className="w-full rounded-xl border border-slate-300 pl-10 pr-10 py-2.5 text-sm text-slate-900 focus:outline-none focus:ring-2 focus:ring-teal-500 focus:border-teal-500"
                />
                <button
                  type="button"
                  onClick={() => setShowPassword((prev) => !prev)}
                  aria-label={showPassword ? "Hide password" : "Show password"}
                  className="absolute right-3 top-1/2 -translate-y-1/2 text-slate-400 hover:text-slate-600"
                >
                  {showPassword ? <EyeOff className="w-4 h-4" /> : <Eye className="w-4 h-4" />}
                </button>
              </div>
            </div>

            <div className="flex items-center justify-between text-sm">
              <label className="inline-flex items-center gap-2 text-slate-600 cursor-pointer">
                <input
                  type="checkbox"
                  checked={rememberMe}
                  onChange={(e) => setRememberMe(e.target.checked)}
                  className="rounded border-slate-300 text-teal-600 focus:ring-teal-500"
                />
                Remember me
              </label>
              <Link
                to="/forgot-password"
                className="font-medium text-teal-700 hover:text-teal-800"
              >
                Forgot password?
              </Link>
            </div>

            <button
              type="submit"
              disabled={loading}
              className="w-full rounded-xl bg-[#0f2942] hover:bg-[#153a5c] text-white font-semibold py-2.5 text-sm transition-colors disabled:opacity-60"
            >
              {loading ? "Signing in..." : "Login"}
            </button>
          </form>

          <div className="mt-6 pt-5 border-t border-slate-100 text-sm text-center text-slate-600 space-y-2">
            <p>
              New to NeuroAssist AI?{" "}
              <Link to="/signup" className="font-semibold text-teal-700 hover:text-teal-800">
                Create an account
              </Link>
            </p>
            <p className="text-xs">
              Need full hospital onboarding?{" "}
              <Link
                to="/hospital/register"
                className="font-medium text-sky-700 hover:text-sky-800"
              >
                Submit a hospital registration request
              </Link>
            </p>
          </div>
        </div>
      </div>
    </div>
  );
}
