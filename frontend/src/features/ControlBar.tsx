import { Pause, Play, RotateCcw } from "lucide-react";
import { api } from "../services/api";
import { useStream } from "../hooks/useStream";
import { pretty } from "../components/ui";

/** Simulation controls: run/pause, speed, machine condition (operator sets the *true* condition of the simulated asset). */
export function ControlBar() {
  const { frame, system } = useStream();
  const c = frame?.control;
  return (
    <div className="flex items-center gap-2">
      <label className="text-[11px] text-slate-400" title="Sets the TRUE condition of the simulated machine (the model never sees it)">Simulated condition</label>
      <select className="rounded-md border border-ink-600 bg-ink-800 px-2 py-1.5 text-xs capitalize text-slate-200"
        value={c?.mode === "auto" ? "auto" : c?.condition ?? "auto"}
        onChange={(e) => api.control({ condition: e.target.value })}>
        <option value="auto">auto (random walk)</option>
        {system?.classes.map((k) => <option key={k} value={k}>{pretty(k)}</option>)}
      </select>
      <select className="rounded-md border border-ink-600 bg-ink-800 px-2 py-1.5 text-xs text-slate-200" value={c?.speed ?? 1}
        onChange={(e) => api.control({ speed: Number(e.target.value) })}>
        {[0.5, 1, 2, 4].map((s) => <option key={s} value={s}>{s}× speed</option>)}
      </select>
      <button className="btn" onClick={() => api.control({ running: !c?.running })}>
        {c?.running ? <><Pause size={13} /> Pause</> : <><Play size={13} /> Run</>}
      </button>
      <button className="btn" title="Reset simulation, faults and lifecycle state" onClick={() => api.control({ reset: true })}><RotateCcw size={13} /> Reset</button>
    </div>
  );
}
