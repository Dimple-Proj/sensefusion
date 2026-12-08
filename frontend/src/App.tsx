import clsx from "clsx";
import { Activity, FlaskConical, Gauge, LayoutDashboard, RefreshCcw, Swords, Wifi, WifiOff, BrainCircuit } from "lucide-react";
import { NavLink, Route, Routes } from "react-router-dom";
import { useStream } from "./hooks/useStream";
import Dashboard from "./pages/Dashboard";
import Monitor from "./pages/Monitor";
import Battlefield from "./pages/Battlefield";
import Inference from "./pages/Inference";
import Recovery from "./pages/Recovery";
import Benchmarks from "./pages/Benchmarks";

const NAV = [
  { to: "/", label: "Operations", icon: LayoutDashboard },
  { to: "/monitor", label: "Sensor Monitor", icon: Activity },
  { to: "/battlefield", label: "Failure Battlefield", icon: Swords },
  { to: "/inference", label: "Inference & Uncertainty", icon: BrainCircuit },
  { to: "/recovery", label: "Recovery Lab", icon: RefreshCcw },
  { to: "/benchmarks", label: "Benchmark Lab", icon: FlaskConical },
];

export default function App() {
  const { connected, frame, system } = useStream();
  return (
    <div className="flex h-full">
      <aside className="flex w-56 shrink-0 flex-col border-r border-ink-700 bg-ink-900">
        <div className="px-4 py-4">
          <div className="flex items-center gap-2">
            <Gauge className="text-cyan-400" size={20} />
            <span className="text-base font-semibold tracking-tight text-white">SenseFusion</span>
          </div>
          <div className="mt-1 text-[10px] uppercase tracking-[0.14em] text-slate-500">Resilient multimodal intelligence</div>
        </div>
        <nav className="flex-1 space-y-0.5 px-2">
          {NAV.map(({ to, label, icon: I }) => (
            <NavLink key={to} to={to} end={to === "/"}
              className={({ isActive }) => clsx("flex items-center gap-2.5 rounded-md px-3 py-2 text-sm transition",
                isActive ? "bg-cyan-500/10 text-cyan-200" : "text-slate-400 hover:bg-ink-800 hover:text-slate-200")}>
              <I size={16} /> {label}
            </NavLink>
          ))}
        </nav>
        <div className="space-y-1 border-t border-ink-700 p-3 text-[11px] text-slate-500">
          <div className="flex items-center gap-1.5">
            {connected ? <Wifi size={12} className="text-emerald-400" /> : <WifiOff size={12} className="text-rose-400" />}
            {connected ? "live stream" : "connecting to backend…"}
          </div>
          {frame && <div className="num">tick {frame.tick} · {frame.latency_ms} ms/frame</div>}
          {system && <div>fusion: <span className="text-slate-300">{system.selected_fusion}</span> · seed {system.seed}</div>}
          <div className="text-[10px] text-slate-600">Asset: simulated motor-pump train #A-01</div>
        </div>
      </aside>
      <main className="min-w-0 flex-1 overflow-y-auto">
        <Routes>
          <Route path="/" element={<Dashboard />} />
          <Route path="/monitor" element={<Monitor />} />
          <Route path="/battlefield" element={<Battlefield />} />
          <Route path="/inference" element={<Inference />} />
          <Route path="/recovery" element={<Recovery />} />
          <Route path="/benchmarks" element={<Benchmarks />} />
        </Routes>
      </main>
    </div>
  );
}

export function PageHeader({ title, sub, right }: { title: string; sub: string; right?: React.ReactNode }) {
  return (
    <div className="flex items-end justify-between gap-4 border-b border-ink-700 bg-ink-900/40 px-6 py-4">
      <div>
        <h1 className="text-lg font-semibold text-white">{title}</h1>
        <p className="text-xs text-slate-400">{sub}</p>
      </div>
      <div className="flex items-center gap-2">{right}</div>
    </div>
  );
}
