import { useEffect, useState } from "react";
import { getHospitals } from "../../services/hospitalService";

export default function HospitalDropdown({
  id = "hospital_id",
  label = "Hospital",
  value,
  onChange,
  disabled = false,
  required = false,
  placeholder = "Select a hospital",
  extraOptions = [],
  onRequestNewHospital = null,
}) {
  const [hospitals, setHospitals] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    let active = true;
    setLoading(true);
    setError("");
    getHospitals()
      .then((items) => {
        if (active) setHospitals(items);
      })
      .catch((err) => {
        if (active) setError(err.message || "Unable to load hospitals.");
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  const handleChange = (e) => {
    const val = e.target.value;
    if (val === "__request_new__" && onRequestNewHospital) {
      onRequestNewHospital();
      return;
    }
    onChange(val);
  };

  return (
    <div>
      <label htmlFor={id} className="block text-sm font-medium text-slate-700 mb-1.5">
        {label} {required && <span className="text-rose-500">*</span>}
      </label>
      <select
        id={id}
        value={value}
        onChange={handleChange}
        disabled={disabled || loading}
        required={required}
        className="w-full rounded-xl border border-slate-300 bg-white px-3.5 py-2.5 text-sm text-slate-900 focus:outline-none focus:ring-2 focus:ring-teal-500 focus:border-teal-500 disabled:bg-slate-100 disabled:text-slate-400"
      >
        <option value="">{loading ? "Loading registered hospitals..." : placeholder}</option>
        {extraOptions.map((opt) => (
          <option key={opt.value} value={opt.value}>
            {opt.label}
          </option>
        ))}
        {hospitals.map((h) => (
          <option key={h.id} value={String(h.id)}>
            {h.hospital_name} — {h.city}
          </option>
        ))}
        {onRequestNewHospital && (
          <option value="__request_new__">+ Request New Hospital</option>
        )}
      </select>
      {error && <p className="mt-1 text-xs text-rose-600">{error}</p>}
    </div>
  );
}
