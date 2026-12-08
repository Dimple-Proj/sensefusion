import { useState } from "react";
import { Area, Bar, BarChart, CartesianGrid, ComposedChart, Legend, Line, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { AlertTriangle } from "lucide-react";
import { PageHeader } from "../App";
import { DecisionCard, LatentTable, ProbBars } from "../components/domain";
import { DECISION_STYLE, Empty, MOD_COLOR, MOD_LABEL, Panel, Pill, STATUS_STYLE, pct, pretty } from "../components/ui";
import { useStream } from "../hooks/useStream";
import { MODALITIES } from "../types/frame";
import { ControlBar } from "../features/ControlBar";

const tooltip = { contentStyle: { background: "#0b1018", border: "1px solid #2a3646", fontSize: 11 } };

export default function Inference() {
  const { frame: f, history, system } = useStream();
  const [latVar, setLatVar] = useState("thermal_stress");
  if (!f) return <><PageHeader title="Inference & Uncertainty" sub="" /><Empty>Waiting for stream…</Empty></>;
  const classes = Object.keys(f.fusion.probs);
  const obs = f.latent.filter((l) => l.status === "OBSERVED");
  const inf = f.latent.filter((l) => l.status === "INFERRED");
  const una = f.latent.filter((l) => l.status === "UNAVAILABLE");
  const contrib = MODALITIES.map((m) => ({ m, gate: f.sensors[m].contribution, influence: f.sensors[m].influence, reliability: f.sensors[m].reliability }));
  const evidence = classes.map((c) => {
    const row: Record<string, number | string> = { c: pretty(c), fused: f.fusion.probs[c] };
    MODALITIES.forEach((m) => { row[m] = f.sensors[m].prediction?.[c] ?? 0; });
    return row;
  });
  return (
    <>
      <PageHeader title="Inference & Uncertainty" sub="What the system observes, what it infers, what it cannot know — and how sure it is" right={<ControlBar />} />
      <div className="grid grid-cols-12 gap-5 px-8 py-6">
        <div className="col-span-12"><DecisionCard f={f} /></div>
        {f.fusion.decision !== "CONFIDENT" && (
          <div className={`col-span-12 flex items-start gap-2 rounded-md border p-3 text-xs ${DECISION_STYLE[f.fusion.decision].cls}`}>
            <AlertTriangle size={16} className="mt-0.5 shrink-0" />
            <div>
              <b>Abstention warning.</b> {DECISION_STYLE[f.fusion.decision].hint} The 90% conformal set is
              {" {"}{f.fusion.conformal_set.map(pretty).join(", ")}{"}"}; operators should not act on a single label.
              {f.missing_information.length > 0 && <> Unobservable right now: {f.missing_information.map(pretty).join(", ")}.</>}
            </div>
          </div>
        )}

        <Panel className="col-span-12 lg:col-span-4" title={<span className="text-cyan-300">Observed — direct sensor evidence</span>}>
          {obs.length ? obs.map((l) => <div key={l.name} className="flex justify-between py-0.5 text-xs"><span className="capitalize">{pretty(l.name)}</span><span className="text-slate-400">{l.supporting.join(", ")}</span></div>)
            : <div className="text-xs text-slate-500">No variable is directly observed by a healthy sensor.</div>}
        </Panel>
        <Panel className="col-span-12 lg:col-span-4" title={<span className="text-amber-300">Inferred — not directly measured</span>}>
          {inf.length ? inf.map((l) => <div key={l.name} className="flex justify-between py-0.5 text-xs"><span className="capitalize">{pretty(l.name)}</span><span className="text-slate-400">{l.basis}</span></div>)
            : <div className="text-xs text-slate-500">Nothing is being inferred.</div>}
          <div className="mt-2 text-[10px] text-slate-500">Inferred values are state estimates, not reconstructed sensor readings.</div>
        </Panel>
        <Panel className="col-span-12 lg:col-span-4" title={<span className="text-slate-400">Unavailable — cannot be estimated</span>}>
          {una.length ? una.map((l) => <div key={l.name} className="py-0.5 text-xs capitalize text-slate-400">{pretty(l.name)} <Pill className={STATUS_STYLE.UNAVAILABLE}>interval ±{l.half_width.toFixed(2)}</Pill></div>)
            : <div className="text-xs text-slate-500">All latent variables are constrained.</div>}
        </Panel>

        <Panel className="col-span-12 xl:col-span-7" title="Latent state estimate (calibrated 90% interval) with simulation ground truth"
          right={<select value={latVar} onChange={(e) => setLatVar(e.target.value)} className="rounded border border-ink-600 bg-ink-800 px-2 py-1 text-xs capitalize">
            {f.latent.map((l) => <option key={l.name} value={l.name}>{pretty(l.name)}</option>)}</select>}>
          <ResponsiveContainer width="100%" height={230}>
            <ComposedChart data={history.map((h) => ({ ...h, band: [h[`lat_lo_${latVar}`], h[`lat_hi_${latVar}`]] }))} margin={{ left: -18, right: 6 }}>
              <CartesianGrid stroke="#1d2735" vertical={false} />
              <XAxis dataKey="t" tick={{ fontSize: 10, fill: "#64748b" }} tickFormatter={(v) => `${Math.round(v)}s`} />
              <YAxis domain={[0, 1]} tick={{ fontSize: 10, fill: "#64748b" }} />
              <Tooltip {...tooltip} />
              <Area dataKey="band" name="90% interval" stroke="none" fill="#22d3ee" fillOpacity={0.15} isAnimationActive={false} />
              <Line dataKey={`lat_${latVar}`} name="estimate" stroke="#22d3ee" dot={false} isAnimationActive={false} />
              <Line dataKey={`gt_${latVar}`} name="ground truth (eval only)" stroke="#a78bfa" strokeDasharray="4 3" dot={false} isAnimationActive={false} />
              <Legend wrapperStyle={{ fontSize: 11 }} />
            </ComposedChart>
          </ResponsiveContainer>
        </Panel>
        <Panel className="col-span-12 xl:col-span-5" title="Modality contribution: gate weight vs. leave-one-out influence">
          <ResponsiveContainer width="100%" height={230}>
            <BarChart data={contrib} margin={{ left: -18, right: 6 }}>
              <CartesianGrid stroke="#1d2735" vertical={false} />
              <XAxis dataKey="m" tick={{ fontSize: 11, fill: "#94a3b8" }} />
              <YAxis domain={[0, 1]} tick={{ fontSize: 10, fill: "#64748b" }} />
              <Tooltip {...tooltip} formatter={(v: number) => v.toFixed(3)} />
              <Bar dataKey="gate" name="gate weight × trust" fill="#22d3ee" />
              <Bar dataKey="influence" name="LOO influence (KL share)" fill="#f59e0b" />
              <Bar dataKey="reliability" name="estimated reliability" fill="#64748b" />
              <Legend wrapperStyle={{ fontSize: 11 }} />
            </BarChart>
          </ResponsiveContainer>
        </Panel>

        <Panel className="col-span-12 xl:col-span-7" title="Evidence: each modality's own prediction vs. fused calibrated posterior">
          <ResponsiveContainer width="100%" height={240}>
            <BarChart data={evidence} margin={{ left: -18, right: 6 }}>
              <CartesianGrid stroke="#1d2735" vertical={false} />
              <XAxis dataKey="c" tick={{ fontSize: 10, fill: "#94a3b8" }} interval={0} />
              <YAxis domain={[0, 1]} tick={{ fontSize: 10, fill: "#64748b" }} />
              <Tooltip {...tooltip} formatter={(v: number) => v.toFixed(3)} />
              {MODALITIES.map((m) => <Bar key={m} dataKey={m} name={MOD_LABEL[m]} fill={MOD_COLOR[m]} fillOpacity={f.sensors[m].present ? 0.8 : 0.1} />)}
              <Bar dataKey="fused" name="fused (calibrated)" fill="#e2e8f0" />
              <Legend wrapperStyle={{ fontSize: 11 }} />
            </BarChart>
          </ResponsiveContainer>
        </Panel>
        <Panel className="col-span-12 xl:col-span-5" title="Uncertainty decomposition">
          <table className="w-full text-xs">
            <thead className="text-[10px] uppercase text-slate-500"><tr><th className="text-left">source</th><th>entropy</th><th>epistemic (MI)</th><th>reliability</th></tr></thead>
            <tbody>
              {MODALITIES.map((m) => (
                <tr key={m} className="border-t border-ink-700">
                  <td className="py-1" style={{ color: MOD_COLOR[m] }}>{m}</td>
                  <td className="num text-center">{f.sensors[m].present ? f.sensors[m].uncertainty.entropy.toFixed(3) : "—"}</td>
                  <td className="num text-center">{f.sensors[m].present ? f.sensors[m].uncertainty.epistemic.toFixed(4) : "—"}</td>
                  <td className="num text-center">{f.sensors[m].present ? pct(f.sensors[m].reliability) : "—"}</td>
                </tr>
              ))}
              <tr className="border-t border-ink-600 font-semibold">
                <td className="py-1">fused</td><td className="num text-center">{f.fusion.entropy.toFixed(3)}</td><td className="text-center text-slate-500">—</td>
                <td className="num text-center">p={f.fusion.confidence.toFixed(3)}</td>
              </tr>
            </tbody>
          </table>
          <div className="mt-3 space-y-1 text-[11px] text-slate-400">
            <div>Calibration: temperature T = <span className="num text-slate-200">{system?.temperature.toFixed(3)}</span> (fit on held-out validation).</div>
            <div>Prediction sets: split-conformal (LAC), α = {system?.conformal_alpha}, Mondrian by # usable sensors.</div>
            <div>Abstention: accept only singleton sets with p ≥ <span className="num text-slate-200">{system?.abstention_tau.toFixed(2)}</span> (target selective risk ≤ 5%).</div>
          </div>
          <div className="mt-3">
            <div className="panel-title mb-1">Temporal belief (history context, sticky HMM)</div>
            <ProbBars probs={f.temporal_belief} />
          </div>
        </Panel>

        <Panel className="col-span-12" title="All latent variables"><LatentTable latent={f.latent} oracle={f.evaluation_oracle.latent} /></Panel>
      </div>
    </>
  );
}
