import { Navigate } from "react-router-dom";
import { getDashboardPathForRole, useAuth } from "../../context/AuthContext";

export default function ProtectedRoute({ allowedRoles = [], children }) {
  const { user, initializing, isAuthenticated } = useAuth();

  if (initializing) {
    return (
      <div className="min-h-screen flex items-center justify-center bg-slate-50">
        <div className="text-center space-y-2">
          <div className="w-8 h-8 border-4 border-sky-200 border-t-sky-700 rounded-full animate-spin mx-auto" />
          <p className="text-sm text-slate-600">Restoring your NeuroAssist AI session...</p>
        </div>
      </div>
    );
  }

  if (!isAuthenticated || !user) {
    return <Navigate to="/login" replace />;
  }

  if (allowedRoles.length > 0 && !allowedRoles.includes(user.role)) {
    return <Navigate to={getDashboardPathForRole(user.role)} replace />;
  }

  return children;
}
