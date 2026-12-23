import { useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { BrainCircuit, Eye, EyeOff, AlertCircle } from "lucide-react";
import RoleDropdown from "../../components/auth/RoleDropdown";
import { useAuth } from "../../context/AuthContext";

const SIGNUP_ROLE_OPTIONS = [
  { value: "doctor", label: "Doctor" },
  { value: "patient", label: "Patient" },
];

const SPECIALIZATIONS = [
  "Radiologist",
  "Neurologist",
  "Neurosurgeon",
  "General Physician",
  "Other Specialist",
];

const INITIAL_FORM = {
  role: "doctor",
  full_name: "",
  email: "",
  phone: "",
  password: "",
  confirm_password: "",
  gender: "",
  state: "",
  city: "",
  terms_accepted: false,
  // Shared free-text hospital fields
  hospital_name: "",
  hospital_address: "",
  // Doctor fields
  medical_registration_number: "",
  registration_authority: "",
  specialization: "Radiologist",
  qualification: "",
  experience_years: "",
  // Patient fields
  date_of_birth: "",
};

export default function Signup() {
  const navigate = useNavigate();
  const { signup } = useAuth();
  const [form, setForm] = useState(INITIAL_FORM);
  const [showPassword, setShowPassword] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const update = (key, value) => setForm((prev) => ({ ...prev, [key]: value }));

  const handleSubmit = async (e) => {
    e.preventDefault();
    setError("");

    if (form.password !== form.confirm_password) {
      setError("Password and confirm password do not match.");
      return;
    }
    if (!form.terms_accepted) {
      setError("Please agree to the Terms and Privacy Policy.");
      return;
    }

    setLoading(true);
    try {
      const payload = {
        role: form.role,
        full_name: form.full_name.trim(),
        email: form.email.trim(),
        phone: form.phone.trim(),
        password: form.password,
        confirm_password: form.confirm_password,
        gender: form.gender || null,
        state: form.state.trim(),
        city: form.city.trim(),
        hospital_name: form.hospital_name.trim() || null,
        hospital_address: form.hospital_address.trim() || null,
        terms_accepted: form.terms_accepted,
      };

      if (form.role === "doctor") {
        payload.medical_registration_number = form.medical_registration_number.trim();
        payload.registration_authority = form.registration_authority.trim();
        payload.specialization = form.specialization;
        payload.qualification = form.qualification.trim();
        payload.experience_years = Number(form.experience_years || 0);
      } else {
        payload.date_of_birth = form.date_of_birth;
      }

      const result = await signup(payload);
      navigate("/login", {
        replace: true,
        state: { successMessage: result.message },
      });
    } catch (err) {
      setError(err.message || "Registration failed. Please check your details.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-[#f0f7ff] via-white to-[#e6f7f5] py-10 px-4">
      <div className="max-w-3xl mx-auto bg-white rounded-2xl shadow-xl border border-slate-200 overflow-hidden">
        <div className="bg-[#0f2942] text-white px-8 py-6 flex items-center justify-between flex-wrap gap-3">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-xl bg-teal-500 flex items-center justify-center">
              <BrainCircuit className="w-6 h-6 text-white" />
            </div>
            <div>
              <h1 className="text-xl font-bold">Create NeuroAssist AI Account</h1>
              <p className="text-xs text-sky-200">
                Register as a Doctor or Patient. Super Admin accounts cannot be created publicly.
              </p>
            </div>
          </div>
          <Link to="/login" className="text-xs font-medium text-teal-300 hover:text-white">
            Already registered? Sign in →
          </Link>
        </div>

        <form onSubmit={handleSubmit} className="p-8 space-y-6">
          {error && (
            <div
              role="alert"
              className="rounded-xl bg-rose-50 border border-rose-200 text-rose-800 px-4 py-3 text-sm flex items-start gap-2"
            >
              <AlertCircle className="w-4 h-4 mt-0.5 shrink-0" />
              <span>{error}</span>
            </div>
          )}

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div className="md:col-span-2">
              <RoleDropdown
                id="signup-role"
                label="Register As"
                value={form.role}
                onChange={(val) => update("role", val)}
                options={SIGNUP_ROLE_OPTIONS}
              />
            </div>

            <div>
              <label className="block text-sm font-medium text-slate-700 mb-1.5">
                Full Name <span className="text-rose-500">*</span>
              </label>
              <input
                type="text"
                required
                value={form.full_name}
                onChange={(e) => update("full_name", e.target.value)}
                placeholder="Dr. A. Sharma / John Doe"
                className="w-full rounded-xl border border-slate-300 px-3.5 py-2.5 text-sm focus:outline-none focus:ring-2 focus:ring-teal-500"
              />
            </div>

            <div>
              <label className="block text-sm font-medium text-slate-700 mb-1.5">
                Email Address <span className="text-rose-500">*</span>
              </label>
              <input
                type="email"
                required
                value={form.email}
                onChange={(e) => update("email", e.target.value)}
                placeholder="name@example.com"
                className="w-full rounded-xl border border-slate-300 px-3.5 py-2.5 text-sm focus:outline-none focus:ring-2 focus:ring-teal-500"
              />
            </div>

            <div>
              <label className="block text-sm font-medium text-slate-700 mb-1.5">
                Mobile Number <span className="text-rose-500">*</span>
              </label>
              <input
                type="tel"
                required
                value={form.phone}
                onChange={(e) => update("phone", e.target.value)}
                placeholder="+91 9876543210"
                className="w-full rounded-xl border border-slate-300 px-3.5 py-2.5 text-sm focus:outline-none focus:ring-2 focus:ring-teal-500"
              />
            </div>

            <div>
              <label className="block text-sm font-medium text-slate-700 mb-1.5">
                Gender (Optional)
              </label>
              <select
                value={form.gender}
                onChange={(e) => update("gender", e.target.value)}
                className="w-full rounded-xl border border-slate-300 bg-white px-3.5 py-2.5 text-sm focus:outline-none focus:ring-2 focus:ring-teal-500"
              >
                <option value="">Prefer not to say</option>
                <option value="Female">Female</option>
                <option value="Male">Male</option>
                <option value="Other">Other</option>
              </select>
            </div>

            <div>
              <label className="block text-sm font-medium text-slate-700 mb-1.5">
                Password <span className="text-rose-500">*</span>
              </label>
              <div className="relative">
                <input
                  type={showPassword ? "text" : "password"}
                  required
                  value={form.password}
                  onChange={(e) => update("password", e.target.value)}
                  placeholder="Min 8 chars, upper, lower, digit, symbol"
                  className="w-full rounded-xl border border-slate-300 px-3.5 pr-10 py-2.5 text-sm focus:outline-none focus:ring-2 focus:ring-teal-500"
                />
                <button
                  type="button"
                  onClick={() => setShowPassword((p) => !p)}
                  aria-label={showPassword ? "Hide password" : "Show password"}
                  className="absolute right-3 top-1/2 -translate-y-1/2 text-slate-400"
                >
                  {showPassword ? <EyeOff className="w-4 h-4" /> : <Eye className="w-4 h-4" />}
                </button>
              </div>
            </div>

            <div>
              <label className="block text-sm font-medium text-slate-700 mb-1.5">
                Confirm Password <span className="text-rose-500">*</span>
              </label>
              <input
                type={showPassword ? "text" : "password"}
                required
                value={form.confirm_password}
                onChange={(e) => update("confirm_password", e.target.value)}
                placeholder="Re-enter password"
                className="w-full rounded-xl border border-slate-300 px-3.5 py-2.5 text-sm focus:outline-none focus:ring-2 focus:ring-teal-500"
              />
            </div>

            <div>
              <label className="block text-sm font-medium text-slate-700 mb-1.5">
                State <span className="text-rose-500">*</span>
              </label>
              <input
                type="text"
                required
                value={form.state}
                onChange={(e) => update("state", e.target.value)}
                placeholder="e.g. Andhra Pradesh"
                className="w-full rounded-xl border border-slate-300 px-3.5 py-2.5 text-sm focus:outline-none focus:ring-2 focus:ring-teal-500"
              />
            </div>

            <div>
              <label className="block text-sm font-medium text-slate-700 mb-1.5">
                City <span className="text-rose-500">*</span>
              </label>
              <input
                type="text"
                required
                value={form.city}
                onChange={(e) => update("city", e.target.value)}
                placeholder="e.g. Vizag"
                className="w-full rounded-xl border border-slate-300 px-3.5 py-2.5 text-sm focus:outline-none focus:ring-2 focus:ring-teal-500"
              />
            </div>
          </div>

          {/* Dynamic Doctor Fields */}
          {form.role === "doctor" && (
            <div className="pt-4 border-t border-slate-200 space-y-4">
              <h3 className="text-sm font-semibold text-[#0f2942]">
                Doctor Credentials (Pending Admin Verification After Signup)
              </h3>
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                <div>
                  <label className="block text-sm font-medium text-slate-700 mb-1.5">
                    Medical Registration Number <span className="text-rose-500">*</span>
                  </label>
                  <input
                    type="text"
                    required
                    value={form.medical_registration_number}
                    onChange={(e) => update("medical_registration_number", e.target.value)}
                    placeholder="e.g. NMC-2026-12345"
                    className="w-full rounded-xl border border-slate-300 px-3.5 py-2.5 text-sm focus:outline-none focus:ring-2 focus:ring-teal-500"
                  />
                </div>
                <div>
                  <label className="block text-sm font-medium text-slate-700 mb-1.5">
                    Medical Registration Authority <span className="text-rose-500">*</span>
                  </label>
                  <input
                    type="text"
                    required
                    value={form.registration_authority}
                    onChange={(e) => update("registration_authority", e.target.value)}
                    placeholder="e.g. National Medical Commission"
                    className="w-full rounded-xl border border-slate-300 px-3.5 py-2.5 text-sm focus:outline-none focus:ring-2 focus:ring-teal-500"
                  />
                </div>
                <div>
                  <label className="block text-sm font-medium text-slate-700 mb-1.5">
                    Specialization <span className="text-rose-500">*</span>
                  </label>
                  <select
                    value={form.specialization}
                    onChange={(e) => update("specialization", e.target.value)}
                    className="w-full rounded-xl border border-slate-300 bg-white px-3.5 py-2.5 text-sm focus:outline-none focus:ring-2 focus:ring-teal-500"
                  >
                    {SPECIALIZATIONS.map((s) => (
                      <option key={s} value={s}>
                        {s}
                      </option>
                    ))}
                  </select>
                </div>
                <div>
                  <label className="block text-sm font-medium text-slate-700 mb-1.5">
                    Professional Qualification <span className="text-rose-500">*</span>
                  </label>
                  <input
                    type="text"
                    required
                    value={form.qualification}
                    onChange={(e) => update("qualification", e.target.value)}
                    placeholder="e.g. MBBS, MD (Radiodiagnosis)"
                    className="w-full rounded-xl border border-slate-300 px-3.5 py-2.5 text-sm focus:outline-none focus:ring-2 focus:ring-teal-500"
                  />
                </div>
                <div>
                  <label className="block text-sm font-medium text-slate-700 mb-1.5">
                    Years of Experience <span className="text-rose-500">*</span>
                  </label>
                  <input
                    type="number"
                    min="0"
                    max="80"
                    required
                    value={form.experience_years}
                    onChange={(e) => update("experience_years", e.target.value)}
                    placeholder="e.g. 6"
                    className="w-full rounded-xl border border-slate-300 px-3.5 py-2.5 text-sm focus:outline-none focus:ring-2 focus:ring-teal-500"
                  />
                </div>
              </div>
            </div>
          )}

          {/* Dynamic Patient Fields */}
          {form.role === "patient" && (
            <div className="pt-4 border-t border-slate-200 space-y-4">
              <h3 className="text-sm font-semibold text-[#0f2942]">
                Patient Details (Unique ID NA-PAT-XXXXXX generated automatically)
              </h3>
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                <div>
                  <label className="block text-sm font-medium text-slate-700 mb-1.5">
                    Date of Birth <span className="text-rose-500">*</span>
                  </label>
                  <input
                    type="date"
                    required
                    value={form.date_of_birth}
                    onChange={(e) => update("date_of_birth", e.target.value)}
                    className="w-full rounded-xl border border-slate-300 px-3.5 py-2.5 text-sm focus:outline-none focus:ring-2 focus:ring-teal-500"
                  />
                </div>
              </div>
            </div>
          )}

          {/* Hospital Details (free-text inputs, no dropdown) */}
          <div className="pt-4 border-t border-slate-200 space-y-4">
            <h3 className="text-sm font-semibold text-[#0f2942]">
              Hospital Details {form.role === "patient" ? "(Optional)" : ""}
            </h3>
            <div className="grid grid-cols-1 gap-4">
              <div>
                <label
                  htmlFor="signup-hospital-name"
                  className="block text-sm font-medium text-slate-700 mb-1.5"
                >
                  Hospital Name{" "}
                  {form.role === "doctor" && <span className="text-rose-500">*</span>}
                </label>
                <input
                  id="signup-hospital-name"
                  type="text"
                  required={form.role === "doctor"}
                  value={form.hospital_name}
                  onChange={(e) => update("hospital_name", e.target.value)}
                  placeholder="Type your hospital name"
                  className="w-full rounded-xl border border-slate-300 px-3.5 py-2.5 text-sm focus:outline-none focus:ring-2 focus:ring-teal-500"
                />
              </div>

              <div>
                <label
                  htmlFor="signup-hospital-address"
                  className="block text-sm font-medium text-slate-700 mb-1.5"
                >
                  Hospital Address{" "}
                  {form.role === "doctor" && <span className="text-rose-500">*</span>}
                </label>
                <textarea
                  id="signup-hospital-address"
                  rows={2}
                  required={form.role === "doctor"}
                  value={form.hospital_address}
                  onChange={(e) => update("hospital_address", e.target.value)}
                  placeholder="Enter full hospital street address, landmark, city, and PIN code"
                  className="w-full rounded-xl border border-slate-300 px-3.5 py-2.5 text-sm focus:outline-none focus:ring-2 focus:ring-teal-500"
                />
              </div>
            </div>
          </div>

          <label className="flex items-start gap-2.5 text-sm text-slate-600 cursor-pointer">
            <input
              type="checkbox"
              checked={form.terms_accepted}
              onChange={(e) => update("terms_accepted", e.target.checked)}
              className="mt-0.5 rounded border-slate-300 text-teal-600 focus:ring-teal-500"
            />
            <span>
              I agree to the Terms of Service and Privacy Policy and understand that NeuroAssist AI
              is a research prototype requiring certified radiologist verification for all clinical
              outputs.
            </span>
          </label>

          <button
            type="submit"
            disabled={loading}
            className="w-full rounded-xl bg-teal-600 hover:bg-teal-700 text-white font-semibold py-3 text-sm transition-colors disabled:opacity-60"
          >
            {loading ? "Creating account..." : "Create Account"}
          </button>
        </form>
      </div>
    </div>
  );
}
