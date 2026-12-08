import { useEffect, useState } from "react";
import clsx from "clsx";
import { Area, AreaChart, CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis, ReferenceArea } from "recharts";
import { Camera, Plug, PlugZap, Save, Skull, Undo2, X } from "lucide-react";
import { PageHeader } from "../App";
import { DecisionCard, EventFeed, LatentTable, ProbBars } from "../components/domain";
import { FusionGraph } from "../components/FusionGraph";
import { Empty, LIFE_STYLE, MOD_COLOR, MOD_ICON, MOD_LABEL, Panel, Pill, pct, pretty } from "../components/ui";
import { useStream } from "../hooks/useStream";
import { api } from "../services/api";
import type { Modality } from "../types/frame";
import { MODALITIES } from "../types/frame";
import { ControlBar } from "../features/ControlBar";

const FAULT_BUTTONS: { type: string; label: string; hint: string }[] = [
  { type: "noise", label: "Noise", hint: "Additive broadband noise" },
  { type: "drift", label: "Drift", hint: "Offset + gain calibration drift" },
  { type: "intermittent", label: "Intermittent", hint: "Random connectivity drop-outs" },
  { type: "delay", label: "Latency", hint: "Readings arrive late (stale state)" },
  { type: "random_missing", label: "Packet loss", hint: "Random missing samples/pixels" },
  { type: "burst_missing", label: "Burst gap", hint: "Contiguous missing segment" },
  { type: "stuck", label: "Stuck", hint: "Frozen / constant readings" },
  { type: "saturation", label: "Saturation", hint: "Clipping at the sensor range" },
  // out-of-distribution faults: never seen in training (pre-registered recovery experiment)
  { type: "crossed", label: "Cross-wired", hint: "Unseen fault: channel carries a neighbouring machine's clean signal" },
  { type: "attenuation", label: "Attenuated", hint: "Unseen fault: loose mount / blocked sensor, signal scaled down" },
];

function SensorControl({ m }: { m: Modality }) {
  const { frame } = useStream();
  const [sev, setSev] = useState(0.7);
  const [ramp, setRamp] = useState(0);
  const [busy, setBusy] = useState(false);
  const s = frame?.sensors[m];
  const Icon = MOD_ICON[m];
  const disconnected = s?.faults.some((f) => f.type === "disconnect");
  const run = async (fn: () => Promise<unknown>) => { setBusy(true); try { await fn(); } finally { setBusy(false); } };
  return (
    <div className="panel p-3">
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2">
          <Icon size={18} style={{ color: MOD_COLOR[m] }} />
          <div>
            <div className="text-sm font-semibold text-white">{MOD_LABEL[m]}</div>
            <div className="text-[10px] uppercase text-slate-500">{m}</div>
          </div>
        </div>
        {s && <Pill className={LIFE_STYLE[s.lifecycle.state]}>{s.lifecycle.state}</Pill>}
      </div>
      <div className="mt-3 grid grid-cols-2 gap-2">
        {disconnected ? (
          <button disabled={busy} className="btn btn-ok col-span-2 justify-center py-2" onClick={() => run(() => api.restore(m))}><Plug size={14} /> Reconnect sensor</button>
        ) : (
          <button disabled={busy} className="btn btn-danger col-span-2 justify-center py-2" onClick={() => run(() => api.addFault({ modality: m, type: "disconnect", severity: 1 }))}><PlugZap size={14} /> Disconnect sensor</button>
        )}
      </div>
      <div className="mt-3">
        <div className="flex justify-between text-[11px] text-slate-400"><span>Fault severity</span><span className="num text-slate-200">{sev.toFixed(2)}</span></div>
        <input type="range" min={0.05} max={1} step={0.05} value={sev} onChange={(e) => setSev(Number(e.target.value))} className="w-full accent-rose-400" />
        <div className="mt-1 flex items-center gap-2 text-[11px] text-slate-400">
          <span>Onset</span>
          {[0, 10, 30].map((r) => (
            <button key={r} onClick={() => setRamp(r)} className={clsx("rounded border px-1.5 py-0.5", ramp === r ? "border-cyan-500/60 text-cyan-200" : "border-ink-600")}>{r === 0 ? "sudden" : `gradual ${r}s`}</button>
          ))}
        </div>
      </div>
      <div className="mt-2 grid grid-cols-4 gap-1.5">
        {FAULT_BUTTONS.map((b) => (
          <button key={b.type} title={b.hint} disabled={busy || disconnected} className="btn justify-center px-1 text-[11px]"
            onClick={() => run(() => api.addFault({ modality: m, type: b.type, severity: sev, ramp_s: ramp }))}>{b.label}</button>
        ))}
      </div>
      <div className="mt-3 min-h-[44px] space-y-1">
        {s?.faults.length ? s.faults.map((f) => (
          <div key={f.id} className="flex items-center justify-between rounded border border-rose-500/30 bg-rose-500/5 px-2 py-1 text-[11px]">
            <span className="text-rose-200">{pretty(f.type)} <span className="num text-rose-300/80">sev {f.effective_severity.toFixed(2)}{f.ramp_s > 0 && f.effective_severity < f.severity ? ` → ${f.severity.toFixed(2)}` : ""}</span></span>
            <button className="text-slate-400 hover:text-white" onClick={() => api.removeFault(f.id)} title="Remove this fault"><X size={12} /></button>
          </div>
        )) : <div className="text-[11px] text-slate-500">No faults injected.</div>}
      </div>
      {s && (
        <div className="mt-2 grid grid-cols-4 gap-1 text-center text-[10px]">
          {[["health", s.health], ["reliab.", s.reliability], ["weight", s.contribution], ["trust", s.trust]].map(([k, v]) => (
            <div key={k as string} className="rounded bg-ink-850 py-1"><div className="text-slate-500">{k}</div><div className="num text-slate-100">{pct(v as number)}</div></div>
          ))}
        </div>
      )}
      <div className="mt-2 flex gap-1.5">
        <button className="btn flex-1 justify-center" onClick={() => api.restore(m)}><Undo2 size={12} /> Restore</button>
        <button className="btn flex-1 justify-center" title="Force validation + recalibration cycle" onClick={() => api.recalibrate(m)}>Re-validate</button>
      </div>
    </div>
  );
}

export default function Battlefield() {
  const { frame: f, history, events, system } = useStream();
  const [snapName, setSnapName] = useState("");
  const [snaps, setSnaps] = useState<any[]>([]);
  const loadSnaps = () => api.experiments().then(setSnaps).catch(() => {});
  useEffect(() => { loadSnaps(); }, []);
  if (!f) return <><PageHeader title="Sensor Failure Battlefield" sub="" /><Empty>Waiting for stream…</Empty></>;

  // shade regions where any sensor was offline
  const shaded: { x1: number; x2: number }[] = [];
  let start: number | null = null;
  history.forEach((h, i) => {
    const off = h.vision_trust + h.audio_trust + h.vibration_trust < 2.99;
    if (off && start === null) start = h.t;
    if ((!off || i === history.length - 1) && start !== null) { shaded.push({ x1: start, x2: h.t }); start = null; }
  });
  const tooltip = { contentStyle: { background: "#0b1018", border: "1px solid #2a3646", fontSize: 11 } };

  return (
    <>
      <PageHeader title="Sensor Failure Battlefield" sub="Break the sensors. Watch the system re-weight evidence, admit uncertainty and recover." right={<ControlBar />} />
      <div className="space-y-5 px-8 py-6">
        <div className="panel flex flex-wrap items-center gap-2 p-3">
          <span className="panel-title mr-2">Scenarios</span>
          {system && Object.entries(system.scenarios).map(([k, t]) => (
            <button key={k} className={clsx("btn", k === "total_blackout" && "btn-danger")} onClick={() => api.scenario(k)}>
              {k === "total_blackout" ? <Skull size={12} /> : null}{t}
            </button>
          ))}
          <button className="btn btn-ok ml-auto" onClick={() => api.restoreAll()}><Undo2 size={13} /> Restore all sensors</button>
        </div>

        <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
          {MODALITIES.map((m) => <SensorControl key={m} m={m} />)}
        </div>

        <div className="grid grid-cols-12 gap-4">
          <div className="col-span-12 xl:col-span-7 space-y-4">
            <DecisionCard f={f} />
            <Panel title="Live signal flow — edge width = fusion weight"><FusionGraph f={f} height={300} /></Panel>
          </div>
          <div className="col-span-12 xl:col-span-5 space-y-4">
            <Panel title="Calibrated state probabilities"><ProbBars probs={f.fusion.probs} set={f.fusion.conformal_set} truth={f.evaluation_oracle.label} /></Panel>
            <Panel title="Impact log">
              <div className="max-h-[230px] overflow-y-auto"><EventFeed events={events} max={40} /></div>
            </Panel>
          </div>

          <Panel className="col-span-12 xl:col-span-6" title="Modality contribution to fusion over time (shaded = a sensor not fully trusted)">
            <ResponsiveContainer width="100%" height={200}>
              <AreaChart data={history} stackOffset="expand" margin={{ left: -18, right: 6 }}>
                <CartesianGrid stroke="#1d2735" vertical={false} />
                <XAxis dataKey="t" type="number" domain={["dataMin", "dataMax"]} tick={{ fontSize: 10, fill: "#64748b" }} tickFormatter={(v) => `${Math.round(v)}s`} />
                <YAxis tick={{ fontSize: 10, fill: "#64748b" }} tickFormatter={(v) => `${Math.round(v * 100)}%`} />
                <Tooltip {...tooltip} formatter={(v: number) => v.toFixed(2)} />
                {shaded.map((r, i) => <ReferenceArea key={i} x1={r.x1} x2={r.x2} fill="#e11d48" fillOpacity={0.07} />)}
                {MODALITIES.map((m) => <Area key={m} type="monotone" dataKey={`${m}_c`} name={m} stackId="1" stroke={MOD_COLOR[m]} fill={MOD_COLOR[m]} fillOpacity={0.45} isAnimationActive={false} />)}
                <Legend wrapperStyle={{ fontSize: 11 }} />
              </AreaChart>
            </ResponsiveContainer>
          </Panel>
          <Panel className="col-span-12 xl:col-span-6" title="Estimated reliability & calibrated confidence over time">
            <ResponsiveContainer width="100%" height={200}>
              <LineChart data={history} margin={{ left: -18, right: 6 }}>
                <CartesianGrid stroke="#1d2735" vertical={false} />
                <XAxis dataKey="t" type="number" domain={["dataMin", "dataMax"]} tick={{ fontSize: 10, fill: "#64748b" }} tickFormatter={(v) => `${Math.round(v)}s`} />
                <YAxis domain={[0, 1]} tick={{ fontSize: 10, fill: "#64748b" }} />
                <Tooltip {...tooltip} formatter={(v: number) => v.toFixed(2)} />
                {shaded.map((r, i) => <ReferenceArea key={i} x1={r.x1} x2={r.x2} fill="#e11d48" fillOpacity={0.07} />)}
                {MODALITIES.map((m) => <Line key={m} type="monotone" dataKey={`${m}_rel`} name={`${m} reliability`} stroke={MOD_COLOR[m]} dot={false} strokeWidth={1.5} isAnimationActive={false} />)}
                <Line type="monotone" dataKey="confidence" name="fused calibrated p" stroke="#e2e8f0" strokeDasharray="4 3" dot={false} isAnimationActive={false} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
              </LineChart>
            </ResponsiveContainer>
          </Panel>

          <Panel className="col-span-12 xl:col-span-7" title="Observed vs inferred vs unavailable information">
            <LatentTable latent={f.latent} oracle={f.evaluation_oracle.latent} />
          </Panel>
          <Panel className="col-span-12 xl:col-span-5" title="Experiment snapshots" right={
            <div className="flex gap-1">
              <input value={snapName} onChange={(e) => setSnapName(e.target.value)} placeholder="experiment name"
                className="w-36 rounded border border-ink-600 bg-ink-800 px-2 py-1 text-xs" />
              <button className="btn" onClick={async () => { await api.snapshot(snapName || `experiment @t${f.tick}`); setSnapName(""); loadSnaps(); }}><Camera size={12} /><Save size={12} /></button>
            </div>}>
            <div className="max-h-[230px] overflow-y-auto">
              <table className="w-full text-[11px]">
                <thead className="text-slate-500"><tr><th className="text-left">name</th><th>faults</th><th>decision</th><th>pred</th><th>truth</th></tr></thead>
                <tbody>
                  {snaps.map((s) => (
                    <tr key={s.id} className="border-t border-ink-700">
                      <td className="py-1 text-slate-200">{s.name}</td>
                      <td className="text-center text-slate-400">{s.config.faults.map((x: any) => `${x.modality[0].toUpperCase()}:${x.type}`).join(" ") || "none"}</td>
                      <td className="text-center">{pretty(s.summary.fusion.decision).toLowerCase()}</td>
                      <td className="text-center capitalize">{pretty(s.summary.fusion.prediction)}</td>
                      <td className="text-center capitalize text-violet-300">{pretty(s.summary.oracle.label)}</td>
                    </tr>
                  ))}
                  {!snaps.length && <tr><td colSpan={5} className="py-3 text-center text-slate-500">Save a snapshot to record the current experiment.</td></tr>}
                </tbody>
              </table>
            </div>
          </Panel>
        </div>
      </div>
    </>
  );
}
