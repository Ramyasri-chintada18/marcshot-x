import { NavLink } from "react-router-dom";
import {
  LayoutDashboard,
  FolderSearch,
  ScanEye,
  FileCheck2,
  BarChart3,
} from "lucide-react";

const navItems = [
  { to: "/", label: "Dashboard", icon: LayoutDashboard },
  { to: "/scans", label: "Scan Selection", icon: FolderSearch },
  { to: "/analysis", label: "MRI Analysis", icon: ScanEye },
  { to: "/review", label: "Summary Review", icon: FileCheck2 },
  { to: "/evaluation", label: "Evaluation", icon: BarChart3 },
];

export default function Sidebar({ flaggedCount = 0 }) {
  return (
    <aside className="w-60 bg-slate-900 text-slate-200 min-h-[calc(100vh-4rem)] p-4 flex flex-col gap-1 shrink-0">
      <p className="px-3 py-2 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
        Navigation
      </p>
      {navItems.map(({ to, label, icon: Icon }) => (
        <NavLink
          key={to}
          to={to}
          end={to === "/"}
          className={({ isActive }) =>
            `flex items-center justify-between px-3 py-2.5 rounded-lg text-sm font-medium transition-colors ${
              isActive
                ? "bg-clinical-600 text-white"
                : "text-slate-300 hover:bg-slate-800 hover:text-white"
            }`
          }
        >
          <span className="flex items-center gap-2.5">
            <Icon className="w-4 h-4" />
            {label}
          </span>
          {to === "/scans" && flaggedCount > 0 && (
            <span className="px-1.5 py-0.5 text-[10px] rounded-full bg-amber-500 text-slate-950 font-semibold">
              {flaggedCount}
            </span>
          )}
        </NavLink>
      ))}
    </aside>
  );
}
