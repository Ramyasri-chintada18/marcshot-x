import { Link } from "react-router-dom";
import mriBg from "../assets/mri-bg.jpg";

export default function LandingPage() {
  return (
    <div
      className="relative h-screen w-screen overflow-hidden flex items-center justify-center bg-black bg-cover bg-center bg-no-repeat"
      style={{
        backgroundImage: `url(${mriBg})`,
      }}
    >
      {/* Thin semi-transparent dark overlay for crisp text visibility */}
      <div className="absolute inset-0 bg-black/45" />

      {/* Centered content */}
      <div className="relative z-10 flex flex-col items-center text-center px-6 max-w-2xl">
        <h1
          className="text-5xl sm:text-6xl md:text-7xl font-bold tracking-tight text-white"
          style={{ textShadow: "0 4px 24px rgba(0, 0, 0, 0.75)" }}
        >
          Neurologist AI
        </h1>

        <p
          className="mt-4 text-lg sm:text-xl text-slate-200 font-light tracking-wide"
          style={{ textShadow: "0 2px 12px rgba(0, 0, 0, 0.7)" }}
        >
          Intelligent Insights for Better Brain Health
        </p>

        <Link
          to="/login"
          className="mt-10 inline-flex items-center justify-center min-w-[240px] px-10 py-3.5 rounded-full text-base font-semibold text-white bg-sky-500/25 border border-sky-300/60 backdrop-blur-md shadow-[0_0_25px_rgba(56,189,248,0.28)] transition-all duration-300 hover:bg-sky-400/40 hover:border-sky-200 hover:scale-105 hover:shadow-[0_0_32px_rgba(56,189,248,0.5)] active:scale-95"
        >
          Login
        </Link>

        <p className="mt-6 text-sm sm:text-base text-slate-200/90">
          Create a new account?{" "}
          <Link
            to="/signup"
            className="text-cyan-300 font-medium transition-colors duration-200 hover:text-cyan-200 hover:underline underline-offset-4"
          >
            Register
          </Link>
        </p>
      </div>
    </div>
  );
}
