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
      <aside className="relative flex w-64 shrink-0 flex-col border-r border-white/[0.06] bg-ink-950/70 backdrop-blur-xl">
        <div className="pointer-events-none absolute inset-x-0 top-0 h-40 bg-gradient-to-b from-cyan-500/10 to-transparent" />
        <div className="relative px-5 pb-5 pt-6">
          <div className="flex items-center gap-3">
            <div className="relative grid h-10 w-10 place-items-center rounded-xl bg-gradient-to-br from-cyan-400 to-violet-500 shadow-[0_0_24px_-4px_rgba(34,211,238,.7)]">
              <Gauge className="text-ink-950" size={20} strokeWidth={2.5} />
            </div>
            <div>
              <div className="brand-text text-lg font-bold tracking-tight">SenseFusion</div>
              <div className="text-[10px] uppercase tracking-[0.16em] text-slate-500">Resilient multimodal AI</div>
            </div>
          </div>
        </div>
        <nav className="relative flex-1 space-y-1 px-3">
          <div className="px-3 pb-2 text-[10px] font-semibold uppercase tracking-[0.18em] text-slate-600">Workspace</div>
          {NAV.map(({ to, label, icon: I }) => (
            <NavLink key={to} to={to} end={to === "/"}
              className={({ isActive }) => clsx("group relative flex items-center gap-3 rounded-lg px-3 py-2.5 text-sm transition",
                isActive ? "bg-gradient-to-r from-cyan-500/15 to-violet-500/5 text-white shadow-[inset_0_0_0_1px_rgba(34,211,238,.25)]"
                  : "text-slate-400 hover:bg-white/[0.04] hover:text-slate-100")}>
              {({ isActive }) => (<>
                <span className={clsx("grid h-7 w-7 place-items-center rounded-md transition",
                  isActive ? "bg-cyan-400/20 text-cyan-300" : "bg-white/[0.03] text-slate-500 group-hover:text-slate-300")}><I size={15} /></span>
                {label}
                {isActive && <span className="absolute right-3 h-1.5 w-1.5 rounded-full bg-cyan-300 shadow-[0_0_8px_rgba(34,211,238,1)]" />}
              </>)}
            </NavLink>
          ))}
        </nav>
        <div className="relative m-3 space-y-1.5 rounded-xl border border-white/[0.06] bg-white/[0.02] p-3 text-[11px] text-slate-500">
          <div className="flex items-center gap-2">
            {connected ? <span className="glow-dot h-2 w-2 rounded-full bg-emerald-400" /> : <WifiOff size={12} className="text-rose-400" />}
            <span className={connected ? "font-medium text-emerald-300" : "text-rose-300"}>{connected ? "Live stream" : "Connecting to backend…"}</span>
            {connected && <Wifi size={12} className="ml-auto text-emerald-400/70" />}
          </div>
          {frame && <div className="num">tick {frame.tick} · {frame.latency_ms} ms/frame</div>}
          {system && <div>fusion <span className="text-slate-300">{system.selected_fusion}</span> · seed {system.seed}</div>}
          <div className="text-[10px] text-slate-600">Asset: simulated motor-pump train #A-01</div>
        </div>
      </aside>
      <main className="page-enter min-w-0 flex-1 overflow-y-auto">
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
    <div className="sticky top-0 z-20 flex items-end justify-between gap-4 border-b border-white/[0.06] bg-ink-950/70 px-8 py-5 backdrop-blur-xl">
      <div>
        <h1 className="text-2xl font-bold tracking-tight text-white">{title}</h1>
        <p className="mt-0.5 text-xs text-slate-400">{sub}</p>
      </div>
      <div className="flex items-center gap-2">{right}</div>
    </div>
  );
}
