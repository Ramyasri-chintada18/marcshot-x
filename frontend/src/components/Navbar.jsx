import { BrainCircuit, AlertTriangle, UserCircle2 } from "lucide-react";

export default function Navbar({ flaggedCount = 0 }) {
  return (
    <header className="h-16 bg-white border-b border-slate-200 px-6 flex items-center justify-between sticky top-0 z-20">
      <div className="flex items-center gap-2.5">
        <div className="w-9 h-9 rounded-lg bg-clinical-600 text-white flex items-center justify-center">
          <BrainCircuit className="w-5 h-5" />
        </div>
        <div>
          <h1 className="text-base font-semibold text-slate-900 leading-tight">
            NeuroAssist-AI
          </h1>
          <p className="text-xs text-slate-500">Radiologist Review Console</p>
        </div>
      </div>

      <div className="flex items-center gap-4">
        {flaggedCount > 0 && (
          <div className="flex items-center gap-1.5 px-3 py-1.5 rounded-full bg-amber-50 border border-amber-200 text-amber-700 text-xs font-medium">
            <AlertTriangle className="w-3.5 h-3.5" />
            <span>{flaggedCount} Flagged Cases</span>
          </div>
        )}
        <div className="flex items-center gap-2 text-sm text-slate-700">
          <UserCircle2 className="w-6 h-6 text-slate-400" />
          <span className="hidden sm:inline font-medium">Doctors</span>
        </div>
      </div>
    </header>
  );
}
