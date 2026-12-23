import { createContext, useCallback, useContext, useEffect, useState } from "react";
import { setAccessToken, setAuthFailureHandler } from "../services/api";
import * as authService from "../services/authService";

const AuthContext = createContext(null);

export function getDashboardPathForRole(role) {
  if (role === "doctor") return "/doctor/dashboard";
  if (role === "patient") return "/patient/dashboard";
  if (role === "super_admin") return "/admin/dashboard";
  return "/login";
}

export function AuthProvider({ children }) {
  const [user, setUser] = useState(null);
  const [initializing, setInitializing] = useState(true);

  const clearSession = useCallback(() => {
    setAccessToken(null);
    setUser(null);
  }, []);

  useEffect(() => {
    setAuthFailureHandler(clearSession);
    // Restore session seamlessly via HttpOnly refresh cookie after page refresh
    authService
      .refreshSession()
      .then((data) => {
        if (data?.user) setUser(data.user);
      })
      .catch(() => {
        setUser(null);
      })
      .finally(() => {
        setInitializing(false);
      });
  }, [clearSession]);

  const login = useCallback(async (credentials) => {
    const data = await authService.login(credentials);
    setUser(data.user);
    return data.user;
  }, []);

  const signup = useCallback(async (payload) => {
    return authService.signup(payload);
  }, []);

  const logout = useCallback(async () => {
    try {
      await authService.logout();
    } finally {
      clearSession();
    }
  }, [clearSession]);

  const switchHospital = useCallback(async (hospitalId) => {
    const data = await authService.switchHospital(hospitalId);
    setUser(data.user);
    return data.user;
  }, []);

  const refreshProfile = useCallback(async () => {
    const freshUser = await authService.getCurrentUser();
    setUser(freshUser);
    return freshUser;
  }, []);

  const value = {
    user,
    initializing,
    isAuthenticated: Boolean(user),
    login,
    signup,
    logout,
    switchHospital,
    refreshProfile,
  };

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth() {
  const ctx = useContext(AuthContext);
  if (!ctx) throw new Error("useAuth must be used inside AuthProvider");
  return ctx;
}
