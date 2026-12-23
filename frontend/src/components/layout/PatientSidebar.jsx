import { FileText, Upload, ShieldCheck, UserCircle2, LogOut } from "lucide-react";

const items = [
  { key: "reports", label: "Reports", icon: FileText },
  { key: "upload", label: "Upload MRI / Report", icon: Upload },
  { key: "consents", label: "Consent & Access", icon: ShieldCheck },
  { key: "profile", label: "My Profile", icon: UserCircle2 },
];

export default function PatientSidebar({ activeTab, onSelectTab, onLogout }) {
  return (
    <aside className="w-64 bg-[#0f2942] text-slate-200 min-h-[calc(100vh-4rem)] p-4 flex flex-col justify-between shrink-0">
      <div className="space-y-1">
        <p className="px-3 py-2 text-[11px] font-semibold uppercase tracking-wider text-teal-300/80">
          Patient Portal
        </p>
        {items.map(({ key, label, icon: Icon }) => (
          <button
            key={key}
            onClick={() => onSelectTab(key)}
            className={`w-full flex items-center gap-2.5 px-3 py-2.5 rounded-xl text-sm font-medium transition-colors ${
              activeTab === key
                ? "bg-teal-600 text-white shadow-sm"
                : "text-slate-300 hover:bg-white/10 hover:text-white"
            }`}
          >
            <Icon className="w-4 h-4" />
            {label}
          </button>
        ))}
      </div>

      <button
        onClick={onLogout}
        className="w-full flex items-center gap-2.5 px-3 py-2.5 rounded-xl text-sm font-medium text-rose-200 hover:bg-rose-500/20 hover:text-white transition-colors"
      >
        <LogOut className="w-4 h-4" />
        Logout
      </button>
    </aside>
  );
}
