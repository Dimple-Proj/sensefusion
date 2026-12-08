import { useEffect, useState } from "react";
import clsx from "clsx";
import { CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { CheckCircle2, CircleDashed, XCircle } from "lucide-react";
import { PageHeader } from "../App";
import { Empty, LIFE_STYLE, MOD_COLOR, MOD_ICON, MOD_LABEL, Meter, Panel, Pill, pretty } from "../components/ui";
import { useStream } from "../hooks/useStream";
import { api } from "../services/api";
import { MODALITIES, type Modality } from "../types/frame";
import { ControlBar } from "../features/ControlBar";

const CHECKS = [
  ["signal_quality", "Signal quality (health ≥ 0.5)"],
  ["distribution", "No distribution shift (OOD ≤ p97.5 clean)"],
  ["reference", "Reference offset within tolerance"],
  ["agreement", "Agrees with other evidence (JS ≤ 0.35)"],
] as const;

const EXPERIMENTS: { label: string; m: Modality; extra?: { type: string; severity: number } }[] = [
  { label: "Camera outage 15 s → clean return", m: "vision" },
  { label: "Camera outage 15 s → returns mis-calibrated (+drift)", m: "vision", extra: { type: "drift", severity: 0.6 } },
  { label: "Accelerometer outage 15 s → returns noisy", m: "vibration", extra: { type: "noise", severity: 0.6 } },
  { label: "Microphone outage 15 s → clean return", m: "audio" },
];

export default function Recovery() {
  const { frame: f, history } = useStream();
  const [records, setRecords] = useState<any[]>([]);
  const [validated, setValidated] = useState(true);
  useEffect(() => {
    const load = () => api.recoveries().then((r) => setRecords(r.records)).catch(() => {});
    load();
    const id = window.setInterval(load, 2500);
    return () => clearInterval(id);
  }, []);
  if (!f) return <><PageHeader title="Recovery Laboratory" sub="" /><Empty>Waiting for stream…</Empty></>;

  const runExp = async (e: (typeof EXPERIMENTS)[number]) => {
    await api.restore(e.m);
    await api.addFault({ modality: e.m, type: "disconnect", severity: 1, duration_s: 15 });
    if (e.extra) await api.addFault({ modality: e.m, type: e.extra.type, severity: e.extra.severity, duration_s: 60 });
  };
  const timeline = history.slice(-120);
  const tooltip = { contentStyle: { background: "#0b1018", border: "1px solid #2a3646", fontSize: 11 } };

  return (
    <>
      <PageHeader title="Recovery Laboratory" sub="Reconnected sensors are validated, recalibrated and re-integrated gradually — never trusted blindly" right={<ControlBar />} />
      <div className="grid grid-cols-12 gap-5 px-8 py-6">
        <Panel className="col-span-12" title="Controlled recovery experiments" right={
          <label className="flex items-center gap-2 text-xs text-slate-300" title="A/B: blind reintegration trusts a reconnected sensor immediately">
            <span className={validated ? "text-emerald-300" : "text-rose-300"}>{validated ? "Validated reintegration" : "Blind trust (baseline)"}</span>
            <input type="checkbox" checked={validated} className="accent-cyan-400" onChange={async (e) => { setValidated(e.target.checked); await api.control({ validated_recovery: e.target.checked }); }} />
          </label>}>
          <div className="flex flex-wrap gap-2">
            {EXPERIMENTS.map((e) => <button key={e.label} className="btn" onClick={() => runExp(e)}>{e.label}</button>)}
          </div>
        </Panel>

        {MODALITIES.map((m) => {
          const s = f.sensors[m];
          const L = s.lifecycle;
          const Icon = MOD_ICON[m];
          const disc = L.discrepancy;
          return (
            <Panel key={m} className="col-span-12 lg:col-span-4" title={<span className="flex items-center gap-2"><Icon size={14} style={{ color: MOD_COLOR[m] }} />{MOD_LABEL[m]}</span>}
              right={<Pill className={LIFE_STYLE[L.state]}>{L.state}</Pill>}>
              <div className="mb-2">
                <div className="flex justify-between text-[11px] text-slate-400"><span>Reintegration trust</span><span className="num text-slate-200">{(L.trust * 100).toFixed(0)}%</span></div>
                <Meter value={L.trust} color="#60a5fa" />
              </div>
              <div className="space-y-1">
                {CHECKS.map(([k, label]) => {
                  const v = L.checks?.[k];
                  const I = v === undefined ? CircleDashed : v ? CheckCircle2 : XCircle;
                  return (
                    <div key={k} className={clsx("flex items-center gap-2 text-xs", v === undefined ? "text-slate-500" : v ? "text-emerald-300" : "text-rose-300")}>
                      <I size={13} /> {label}
                      {k === "agreement" && typeof L.checks?.js_divergence === "number" && <span className="num ml-auto text-slate-400">JS {(L.checks.js_divergence as number).toFixed(3)}</span>}
                    </div>
                  );
                })}
              </div>
              <div className="mt-2 text-[11px] text-slate-400">
                {L.state === "RECOVERING" ? `Validation streak ${L.pass_streak} · trust ramps after 2 consecutive passes`
                  : L.state === "UNAVAILABLE" ? "Offline — state for this sensor's variables is inferred from other modalities and history."
                    : "Operating."}
              </div>
              {L.recalibrated && <div className="mt-1 text-[11px] text-teal-300">Operational re-zeroing applied: correction {L.correction >= 0 ? "+" : ""}{L.correction.toFixed(3)} (no model retraining)</div>}
              {disc?.z && Object.keys(disc.z).length > 0 && (
                <div className="mt-2">
                  <div className="panel-title mb-1">Inferred-while-missing vs. observed on return</div>
                  <table className="w-full text-[11px]">
                    <thead className="text-slate-500"><tr><th className="text-left">variable</th><th>inferred</th><th>observed</th><th>|z|</th></tr></thead>
                    <tbody>
                      {Object.keys(disc.z).map((v) => (
                        <tr key={v} className="border-t border-ink-700">
                          <td className="capitalize">{pretty(v)}</td>
                          <td className="num text-center text-amber-300">{disc.predicted?.[v]?.toFixed(2)}</td>
                          <td className="num text-center text-cyan-300">{disc.observed?.[v]?.toFixed(2)}</td>
                          <td className={clsx("num text-center", (disc.z?.[v] ?? 0) > 2 ? "text-rose-300" : "text-slate-300")}>{disc.z?.[v]?.toFixed(2)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </Panel>
          );
        })}

        <Panel className="col-span-12 xl:col-span-7" title="Trust ramp and health during reconnection">
          <ResponsiveContainer width="100%" height={220}>
            <LineChart data={timeline} margin={{ left: -18, right: 6 }}>
              <CartesianGrid stroke="#1d2735" vertical={false} />
              <XAxis dataKey="t" tick={{ fontSize: 10, fill: "#64748b" }} tickFormatter={(v) => `${Math.round(v)}s`} />
              <YAxis domain={[0, 1]} tick={{ fontSize: 10, fill: "#64748b" }} />
              <Tooltip {...tooltip} formatter={(v: number) => v.toFixed(2)} />
              {MODALITIES.map((m) => <Line key={m} type="stepAfter" dataKey={`${m}_trust`} name={`${m} trust`} stroke={MOD_COLOR[m]} dot={false} strokeWidth={2} isAnimationActive={false} />)}
              {MODALITIES.map((m) => <Line key={`${m}h`} type="monotone" dataKey={`${m}_h`} name={`${m} health`} stroke={MOD_COLOR[m]} strokeDasharray="3 3" dot={false} strokeWidth={1} isAnimationActive={false} />)}
              <Legend wrapperStyle={{ fontSize: 10 }} />
            </LineChart>
          </ResponsiveContainer>
        </Panel>
        <Panel className="col-span-12 xl:col-span-5" title="Prediction changes (top: system, bottom: ground truth)">
          <div className="space-y-1">
            <div className="flex h-5 overflow-hidden rounded">
              {timeline.map((h) => <div key={h.tick} className="flex-1" title={`t${h.tick}: ${h.pred} (${h.decision})`}
                style={{ background: h.decision === "CONFIDENT" ? (h.correct ? "#059669" : "#e11d48") : h.decision === "AMBIGUOUS" ? "#b45309" : "#475569" }} />)}
            </div>
            <div className="flex h-3 overflow-hidden rounded">
              {timeline.map((h) => <div key={h.tick} className="flex-1" style={{ background: h.truth === "normal" ? "#1e293b" : "#7c3aed" }} title={`truth: ${h.truth}`} />)}
            </div>
            <div className="flex flex-wrap gap-3 pt-1 text-[10px] text-slate-400">
              <span><i className="mr-1 inline-block h-2 w-2 bg-emerald-600" />confident & correct</span>
              <span><i className="mr-1 inline-block h-2 w-2 bg-rose-600" />confident & wrong</span>
              <span><i className="mr-1 inline-block h-2 w-2 bg-amber-700" />ambiguous</span>
              <span><i className="mr-1 inline-block h-2 w-2 bg-slate-600" />abstained</span>
              <span><i className="mr-1 inline-block h-2 w-2 bg-violet-600" />true fault (eval only)</span>
            </div>
          </div>
        </Panel>

        <Panel className="col-span-12" title="Recovery records (persisted)">
          <div className="max-h-[260px] overflow-y-auto">
            <table className="w-full text-xs">
              <thead className="text-[10px] uppercase text-slate-500">
                <tr><th className="text-left">sensor</th><th>mode</th><th>trigger</th><th>outage start</th><th>reconnect</th><th>full trust</th><th>recovery time</th><th>recalibrated</th><th>correction</th><th>max |z| discrepancy</th><th>failed checks</th></tr>
              </thead>
              <tbody>
                {records.map((r) => (
                  <tr key={r.id} className="border-t border-ink-700 text-center">
                    <td className="py-1 text-left" style={{ color: MOD_COLOR[r.modality as Modality] }}>{r.modality}</td>
                    <td>{r.validated ? "validated" : <span className="text-rose-300">blind</span>}</td>
                    <td className="text-slate-400">{r.trigger || "reconnection"}</td>
                    <td className="num">{r.outage_start ?? "—"}</td>
                    <td className="num">{r.reconnect_tick}</td>
                    <td className="num">{r.full_trust_tick}</td>
                    <td className="num">{(r.recovery_ticks * 0.5).toFixed(1)} s</td>
                    <td>{r.recalibrated ? <span className="text-teal-300">yes</span> : "no"}</td>
                    <td className="num">{r.correction?.toFixed(3)}</td>
                    <td className="num">{r.max_discrepancy?.toFixed(2)}</td>
                    <td className="text-slate-400">{Object.entries(r.checks_failed || {}).map(([k, v]) => `${k}×${v}`).join(", ") || "—"}</td>
                  </tr>
                ))}
                {!records.length && <tr><td colSpan={11} className="py-4 text-center text-slate-500">No recoveries yet — run an experiment above.</td></tr>}
              </tbody>
            </table>
          </div>
        </Panel>
      </div>
    </>
  );
}
