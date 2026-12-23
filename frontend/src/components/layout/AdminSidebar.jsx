import {
  LayoutDashboard,
  Building2,
  Stethoscope,
  Users,
  ScrollText,
  LogOut,
} from "lucide-react";

const items = [
  { key: "overview", label: "Overview", icon: LayoutDashboard },
  { key: "hospitals", label: "Hospitals", icon: Building2 },
  { key: "doctors", label: "Doctors Verification", icon: Stethoscope },
  { key: "users", label: "User Management", icon: Users },
  { key: "audit", label: "Audit Logs", icon: ScrollText },
];

export default function AdminSidebar({
  activeTab,
  onSelectTab,
  pendingDoctors = 0,
  pendingHospitals = 0,
  onLogout,
}) {
  return (
    <aside className="w-64 bg-[#0f2942] text-slate-200 min-h-[calc(100vh-4rem)] p-4 flex flex-col justify-between shrink-0">
      <div className="space-y-1">
        <p className="px-3 py-2 text-[11px] font-semibold uppercase tracking-wider text-sky-300/80">
          Super Admin
        </p>
        {items.map(({ key, label, icon: Icon }) => {
          const badge =
            key === "doctors"
              ? pendingDoctors
              : key === "hospitals"
              ? pendingHospitals
              : 0;
          return (
            <button
              key={key}
              onClick={() => onSelectTab(key)}
              className={`w-full flex items-center justify-between px-3 py-2.5 rounded-xl text-sm font-medium transition-colors ${
                activeTab === key
                  ? "bg-teal-600 text-white shadow-sm"
                  : "text-slate-300 hover:bg-white/10 hover:text-white"
              }`}
            >
              <span className="flex items-center gap-2.5">
                <Icon className="w-4 h-4" />
                {label}
              </span>
              {badge > 0 && (
                <span className="px-1.5 py-0.5 text-[10px] rounded-full bg-amber-400 text-slate-950 font-semibold">
                  {badge}
                </span>
              )}
            </button>
          );
        })}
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
