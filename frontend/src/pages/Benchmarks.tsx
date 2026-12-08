import { useEffect, useMemo, useState } from "react";
import clsx from "clsx";
import { Bar, BarChart, CartesianGrid, ComposedChart, Legend, Line, LineChart, ResponsiveContainer, Scatter, Tooltip, XAxis, YAxis, ErrorBar } from "recharts";
import { PageHeader } from "../App";
import { Empty, Panel, Pill, pretty } from "../components/ui";
import { api } from "../services/api";

const tooltip = { contentStyle: { background: "#0b1018", border: "1px solid #2a3646", fontSize: 11 } };
const FUSION_METHODS = ["static_poe", "naive_impute", "reliability_poe", "early_masked", "gated_poe", "gated_moe_joint", "sensefusion"];
const METHOD_COLOR: Record<string, string> = {
  "single:vision": "#f472b6", "single:audio": "#a78bfa", "single:vibration": "#38bdf8",
  static_poe: "#64748b", naive_impute: "#ef4444", reliability_poe: "#f59e0b", early_masked: "#84cc16",
  gated_poe: "#14b8a6", gated_moe_joint: "#06b6d4", sensefusion: "#22d3ee",
};
const SHORT: Record<string, string> = {
  "single:vision": "A·vision", "single:audio": "A·audio", "single:vibration": "A·vibration", static_poe: "B·static",
  naive_impute: "C·naive impute", reliability_poe: "D·reliab.-weighted", early_masked: "E·early+masks",
  gated_poe: "G·gated PoE", gated_moe_joint: "H·gated MoE", sensefusion: "SenseFusion",
};
const ms = (x: any, d = 3) => (x ? `${x.mean.toFixed(d)} ± ${x.std.toFixed(d)}` : "—");

export default function Benchmarks() {
  const [b, setB] = useState<any>(null);
  const [rec, setRec] = useState<any>(null);
  const [err, setErr] = useState<string | null>(null);
  const [exps, setExps] = useState<any[]>([]);
  const [group, setGroup] = useState("single_missing");
  const [calSc, setCalSc] = useState("random_mixed");
  useEffect(() => {
    api.benchmarks().then(setB).catch((e) => setErr(String(e)));
    api.recoveryBench().then(setRec).catch(() => {});
    api.experiments().then(setExps).catch(() => {});
  }, []);

  const groupRows = useMemo(() => {
    if (!b) return [];
    const sc = Object.entries<any>(b.scenarios).filter(([, v]) => v.group === group);
    return sc.map(([name, v]) => {
      const row: any = { name: name.replace(/^[a-z_]+:/, "") };
      for (const [m, r] of Object.entries<any>(v.methods)) if (r?.accuracy) { row[m] = r.accuracy.mean; row[`${m}_err`] = r.accuracy.std; }
      return row;
    });
  }, [b, group]);

  if (err) return <><PageHeader title="Benchmark Laboratory" sub="" /><div className="px-8 py-6"><Empty>No benchmark results yet ({err}). Run <code className="mx-1">python scripts/run_benchmark.py</code></Empty></div></>;
  if (!b) return <><PageHeader title="Benchmark Laboratory" sub="" /><Empty>Loading results…</Empty></>;

  const groups = Object.keys(b.groups);
  const methodsInGroup = Object.keys(b.groups[group]?.methods || {});
  const sf = b.scenarios[calSc]?.sensefusion_detail;
  const relDiag = (sf?.reliability_diagram || []).filter((x: any) => x.count > 0).map((x: any, i: number) => ({
    conf: x.confidence, acc: x.accuracy, count: x.count,
    static_acc: sf.reliability_diagram_uncalibrated_static?.[i]?.accuracy, static_conf: sf.reliability_diagram_uncalibrated_static?.[i]?.confidence,
  }));
  const staticDiag = (sf?.reliability_diagram_uncalibrated_static || []).filter((x: any) => x.count > 0).map((x: any) => ({ conf: x.confidence, acc: x.accuracy }));
  const gradual = (prefix: string) => Object.entries<any>(b.scenarios).filter(([n]) => n.startsWith(prefix)).map(([, v]) => {
    const row: any = { severity: v.severity };
    for (const m of FUSION_METHODS) if (v.methods[m]?.accuracy) row[m] = v.methods[m].accuracy.mean;
    for (const m of ["single:audio", "single:vision"]) if (v.methods[m]?.accuracy) row[m] = v.methods[m].accuracy.mean;
    return row;
  });

  return (
    <>
      <PageHeader title="Benchmark Laboratory" sub={`Held-out test split · ${b.n_test_per_scenario} samples/scenario · seeds ${b.seeds.join(", ")} · generated ${b.generated_at}`}
        right={<Pill className="border-cyan-500/40 text-cyan-200">all numbers from experiments/results/*.json</Pill>} />
      <div className="grid grid-cols-12 gap-5 px-8 py-6">
        <Panel className="col-span-12" title="Accuracy by failure group (mean over scenarios in group; mean ± std over seeds)">
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead className="text-[10px] uppercase text-slate-500">
                <tr><th className="text-left">method</th>{groups.map((g) => <th key={g} className="px-2">{pretty(g)}</th>)}</tr>
              </thead>
              <tbody>
                {Object.keys(b.groups[groups[0]].methods).map((m) => (
                  <tr key={m} className={clsx("border-t border-ink-700", m === "sensefusion" && "bg-cyan-500/5")}>
                    <td className="py-1.5 pr-2" style={{ color: METHOD_COLOR[m] }}>{b.method_labels[m] || m}</td>
                    {groups.map((g) => {
                      const v = b.groups[g].methods[m]?.accuracy;
                      const all = Object.values<any>(b.groups[g].methods).map((x) => x?.accuracy?.mean ?? -1);
                      const best = v && v.mean >= Math.max(...all) - 1e-9;
                      return <td key={g} className={clsx("num px-2 text-center", best ? "font-semibold text-emerald-300" : "text-slate-300")}>{v ? `${(v.mean * 100).toFixed(1)}` : "n/a"}{v && <span className="text-[9px] text-slate-500"> ±{(v.std * 100).toFixed(1)}</span>}</td>;
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
            <div className="mt-2 text-[10px] text-slate-500">Accuracy in % (argmax, no abstention). "n/a": a single-modality model whose sensor is disconnected in at least one scenario of the group. Best per column in green.</div>
          </div>
        </Panel>

        <Panel className="col-span-12" title="Per-scenario accuracy" right={
          <select value={group} onChange={(e) => setGroup(e.target.value)} className="rounded border border-ink-600 bg-ink-800 px-2 py-1 text-xs">
            {groups.map((g) => <option key={g} value={g}>{pretty(g)}</option>)}</select>}>
          <ResponsiveContainer width="100%" height={280}>
            <BarChart data={groupRows} margin={{ left: -10, right: 6 }}>
              <CartesianGrid stroke="#1d2735" vertical={false} />
              <XAxis dataKey="name" tick={{ fontSize: 10, fill: "#94a3b8" }} interval={0} />
              <YAxis domain={[0, 1]} tick={{ fontSize: 10, fill: "#64748b" }} />
              <Tooltip {...tooltip} formatter={(v: number) => v.toFixed(3)} />
              {methodsInGroup.map((m) => (
                <Bar key={m} dataKey={m} name={SHORT[m] || m} fill={METHOD_COLOR[m] || "#94a3b8"}>
                  <ErrorBar dataKey={`${m}_err`} stroke="#cbd5e1" width={2} />
                </Bar>
              ))}
              <Legend wrapperStyle={{ fontSize: 10 }} />
            </BarChart>
          </ResponsiveContainer>
        </Panel>

        <Panel className="col-span-12 xl:col-span-6" title="Graceful degradation — microphone noise severity">
          <ResponsiveContainer width="100%" height={230}>
            <LineChart data={gradual("gradual:noise_audio")} margin={{ left: -10, right: 6 }}>
              <CartesianGrid stroke="#1d2735" />
              <XAxis dataKey="severity" tick={{ fontSize: 10, fill: "#64748b" }} />
              <YAxis domain={[0.3, 1]} tick={{ fontSize: 10, fill: "#64748b" }} />
              <Tooltip {...tooltip} formatter={(v: number) => v.toFixed(3)} />
              {["single:audio", ...FUSION_METHODS].map((m) => <Line key={m} dataKey={m} name={SHORT[m]} stroke={METHOD_COLOR[m]} strokeWidth={m === "sensefusion" ? 3 : 1.5} dot isAnimationActive={false} />)}
              <Legend wrapperStyle={{ fontSize: 10 }} />
            </LineChart>
          </ResponsiveContainer>
        </Panel>
        <Panel className="col-span-12 xl:col-span-6" title="Graceful degradation — thermal camera calibration drift">
          <ResponsiveContainer width="100%" height={230}>
            <LineChart data={gradual("gradual:drift_vision")} margin={{ left: -10, right: 6 }}>
              <CartesianGrid stroke="#1d2735" />
              <XAxis dataKey="severity" tick={{ fontSize: 10, fill: "#64748b" }} />
              <YAxis domain={[0.3, 1]} tick={{ fontSize: 10, fill: "#64748b" }} />
              <Tooltip {...tooltip} formatter={(v: number) => v.toFixed(3)} />
              {["single:vision", ...FUSION_METHODS].map((m) => <Line key={m} dataKey={m} name={SHORT[m]} stroke={METHOD_COLOR[m]} strokeWidth={m === "sensefusion" ? 3 : 1.5} dot isAnimationActive={false} />)}
              <Legend wrapperStyle={{ fontSize: 10 }} />
            </LineChart>
          </ResponsiveContainer>
        </Panel>

        <Panel className="col-span-12 xl:col-span-6" title="Calibration (reliability diagram)" right={
          <select value={calSc} onChange={(e) => setCalSc(e.target.value)} className="rounded border border-ink-600 bg-ink-800 px-2 py-1 text-xs">
            {Object.keys(b.scenarios).map((n) => <option key={n} value={n}>{n}</option>)}</select>}>
          <ResponsiveContainer width="100%" height={250}>
            <ComposedChart margin={{ left: -10, right: 6 }}>
              <CartesianGrid stroke="#1d2735" />
              <XAxis type="number" dataKey="conf" domain={[0, 1]} tick={{ fontSize: 10, fill: "#64748b" }} label={{ value: "confidence", fontSize: 10, fill: "#64748b", position: "insideBottom", offset: -2 }} />
              <YAxis type="number" domain={[0, 1]} tick={{ fontSize: 10, fill: "#64748b" }} />
              <Tooltip {...tooltip} />
              <Line data={[{ conf: 0, acc: 0 }, { conf: 1, acc: 1 }]} dataKey="acc" stroke="#475569" strokeDasharray="4 4" dot={false} name="perfect calibration" isAnimationActive={false} />
              <Line data={staticDiag} dataKey="acc" stroke="#64748b" name="B static (uncalibrated)" isAnimationActive={false} />
              <Line data={relDiag} dataKey="acc" stroke="#22d3ee" strokeWidth={2} name="SenseFusion (calibrated)" isAnimationActive={false} />
              <Scatter data={relDiag} dataKey="acc" fill="#22d3ee" />
              <Legend wrapperStyle={{ fontSize: 10 }} />
            </ComposedChart>
          </ResponsiveContainer>
        </Panel>
        <Panel className="col-span-12 xl:col-span-6" title={`Probabilistic quality & selective prediction — ${calSc}`}>
          <table className="w-full text-xs">
            <thead className="text-[10px] uppercase text-slate-500"><tr><th className="text-left">method</th><th>accuracy</th><th>NLL</th><th>Brier</th><th>ECE</th><th>AURC</th></tr></thead>
            <tbody>
              {Object.entries<any>(b.scenarios[calSc].methods).filter(([, v]) => v).map(([m, v]) => (
                <tr key={m} className={clsx("border-t border-ink-700", m === "sensefusion" && "bg-cyan-500/5")}>
                  <td className="py-1" style={{ color: METHOD_COLOR[m] }}>{SHORT[m] || m}</td>
                  <td className="num text-center">{ms(v.accuracy)}</td><td className="num text-center">{ms(v.nll)}</td>
                  <td className="num text-center">{ms(v.brier)}</td><td className="num text-center">{ms(v.ece)}</td><td className="num text-center">{ms(v.aurc)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          {(() => {
            const s = b.scenarios[calSc].methods.sensefusion;
            const d = b.scenarios[calSc].sensefusion_detail;
            return (
              <div className="mt-3 grid grid-cols-2 gap-x-6 gap-y-1 text-xs">
                <div className="flex justify-between"><span className="text-slate-400">Coverage (accepted)</span><span className="num">{ms(s.coverage)}</span></div>
                <div className="flex justify-between"><span className="text-slate-400">Selective risk</span><span className="num">{ms(s.selective_risk)}</span></div>
                <div className="flex justify-between"><span className="text-slate-400">Conformal coverage (target 0.90)</span><span className="num">{ms(s.conformal_coverage)}</span></div>
                <div className="flex justify-between"><span className="text-slate-400">Mean set size</span><span className="num">{ms(s.conformal_mean_set_size, 2)}</span></div>
                <div className="flex justify-between"><span className="text-slate-400">Accuracy 95% CI (seed 0, bootstrap)</span><span className="num">{d.accuracy_ci95?.map((x: number) => x.toFixed(3)).join("–")}</span></div>
                <div className="flex justify-between"><span className="text-slate-400">Δacc vs static, 95% CI</span><span className="num">{d.acc_gain_vs_static_ci95?.map((x: number) => (x >= 0 ? "+" : "") + x.toFixed(3)).join(" … ")}</span></div>
                <div className="flex justify-between"><span className="text-slate-400">Latent MAE (mean of 5)</span><span className="num">{ms(s.latent_mae_mean)}</span></div>
                <div className="flex justify-between"><span className="text-slate-400">Fusion latency / sample</span><span className="num">{s.fusion_ms_per_sample ? `${s.fusion_ms_per_sample.mean.toFixed(3)} ms` : "—"}</span></div>
              </div>
            );
          })()}
          {b.scenarios[calSc].sensefusion_detail.decisions && (
            <div className="mt-3 flex h-4 overflow-hidden rounded text-[9px]">
              {Object.entries<number>(b.scenarios[calSc].sensefusion_detail.decisions).map(([k, v]) => v > 0 && (
                <div key={k} title={`${k}: ${(v * 100).toFixed(1)}%`} style={{ width: `${v * 100}%`, background: { CONFIDENT: "#059669", AMBIGUOUS: "#b45309", INSUFFICIENT_EVIDENCE: "#c2410c", NO_EVIDENCE: "#be123c" }[k] }} className="flex items-center justify-center text-white/80">{v > 0.08 ? pretty(k).toLowerCase() : ""}</div>
              ))}
            </div>
          )}
        </Panel>

        <Panel className="col-span-12 xl:col-span-6" title="Selective prediction: risk vs. coverage (SenseFusion)">
          <ResponsiveContainer width="100%" height={220}>
            <LineChart data={b.scenarios[calSc].sensefusion_detail.risk_coverage || []} margin={{ left: -10, right: 6 }}>
              <CartesianGrid stroke="#1d2735" />
              <XAxis dataKey="coverage" type="number" domain={[0, 1]} tick={{ fontSize: 10, fill: "#64748b" }} tickFormatter={(v) => v.toFixed(1)} />
              <YAxis tick={{ fontSize: 10, fill: "#64748b" }} />
              <Tooltip {...tooltip} formatter={(v: number) => v.toFixed(3)} />
              <Line dataKey="risk" stroke="#22d3ee" dot={false} strokeWidth={2} isAnimationActive={false} name="error rate among accepted" />
            </LineChart>
          </ResponsiveContainer>
        </Panel>
        <Panel className="col-span-12 xl:col-span-6" title="Are the health & reliability estimators real? (held-out, random faults)">
          <table className="w-full text-xs">
            <thead className="text-[10px] uppercase text-slate-500"><tr><th className="text-left">sensor</th><th>health AUROC: detect degradation</th><th>reliability AUROC: predict correctness</th><th>baseline: max-softmax AUROC</th><th>reliability Brier</th></tr></thead>
            <tbody>
              {Object.entries<any>(b.estimators).map(([m, v]) => (
                <tr key={m} className="border-t border-ink-700 text-center">
                  <td className="py-1 text-left">{m}</td>
                  <td className="num">{ms(v.health_auroc_detect_degradation)}</td>
                  <td className="num">{ms(v.reliability_auroc_predict_correct)}</td>
                  <td className="num text-slate-400">{ms(v.naive_maxprob_auroc_predict_correct)}</td>
                  <td className="num">{ms(v.reliability_brier)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <div className="mt-4 panel-title mb-1">Fusion model selection (validation NLL after temperature scaling)</div>
          <table className="w-full text-xs">
            <thead className="text-[10px] uppercase text-slate-500"><tr><th className="text-left">seed</th><th>selected</th>{["early_masked", "gated_poe", "gated_moe_joint"].map((c) => <th key={c}>{SHORT[c]}</th>)}</tr></thead>
            <tbody>
              {Object.entries<any>(b.selection).map(([s, v]) => (
                <tr key={s} className="border-t border-ink-700 text-center">
                  <td className="py-1 text-left">{s}</td><td className="text-cyan-300">{v.selected}</td>
                  {["early_masked", "gated_poe", "gated_moe_joint"].map((c) => <td key={c} className={clsx("num", v.selected === c && "text-cyan-300")}>{v.candidates[c]?.val_nll_ts?.toFixed(4)}</td>)}
                </tr>
              ))}
            </tbody>
          </table>
        </Panel>

        <Panel className="col-span-12" title="Recovery benchmark: validated reintegration vs. blind trust">
          {rec ? (
            <div className="overflow-x-auto">
              <table className="w-full text-xs">
                <thead className="text-[10px] uppercase text-slate-500">
                  <tr><th className="text-left">scenario</th><th>policy</th><th>acc. after reconnect</th><th>confident-error rate</th><th>false-alarm rate</th><th>time to full trust (s)</th><th>runs</th></tr>
                </thead>
                <tbody>
                  {rec.rows.map((r: any, i: number) => (
                    <tr key={i} className={clsx("border-t border-ink-700 text-center", r.policy === "validated" && "bg-cyan-500/5")}>
                      <td className="py-1 text-left">{r.scenario}</td><td className={r.policy === "validated" ? "text-cyan-300" : "text-rose-300"}>{r.policy}</td>
                      <td className="num">{ms(r.accuracy_after)}</td><td className="num">{ms(r.confident_error_rate)}</td>
                      <td className="num">{ms(r.false_alarm_rate)}</td><td className="num">{ms(r.time_to_full_trust_s, 1)}</td><td className="num">{r.n_runs}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <div className="mt-2 text-[10px] text-slate-500">{rec.description}</div>
            </div>
          ) : <Empty>Run <code className="mx-1">python scripts/run_recovery_benchmark.py</code></Empty>}
        </Panel>

        <Panel className="col-span-12 xl:col-span-6" title="Independent modality encoders (clean validation)">
          <table className="w-full text-xs">
            <thead className="text-[10px] uppercase text-slate-500"><tr><th className="text-left">seed / modality</th><th>accuracy</th><th>macro-F1</th><th>ECE</th><th>latent R² (bw, imb, lub, therm, load)</th></tr></thead>
            <tbody>
              {b.encoders && Object.entries<any>(b.encoders).flatMap(([s, mods]) => Object.entries<any>(mods).map(([m, v]) => (
                <tr key={`${s}${m}`} className="border-t border-ink-700 text-center">
                  <td className="py-1 text-left">{s} / {m}</td><td className="num">{v.accuracy.toFixed(3)}</td><td className="num">{v.macro_f1.toFixed(3)}</td>
                  <td className="num">{v.ece.toFixed(3)}</td><td className="num">{v.latent_r2.map((x: number) => x.toFixed(2)).join(" ")}</td>
                </tr>
              )))}
            </tbody>
          </table>
        </Panel>
        <Panel className="col-span-12 xl:col-span-6" title="Experiment history (battlefield snapshots)">
          <div className="max-h-[260px] overflow-y-auto">
            <table className="w-full text-xs">
              <thead className="text-[10px] uppercase text-slate-500"><tr><th className="text-left">#</th><th className="text-left">name</th><th>decision</th><th>prediction</th><th>truth</th><th>p</th></tr></thead>
              <tbody>
                {exps.map((x) => (
                  <tr key={x.id} className="border-t border-ink-700 text-center">
                    <td className="text-left">{x.id}</td><td className="text-left">{x.name}</td><td>{pretty(x.summary.fusion.decision).toLowerCase()}</td>
                    <td className="capitalize">{pretty(x.summary.fusion.prediction)}</td><td className="capitalize text-violet-300">{pretty(x.summary.oracle.label)}</td>
                    <td className="num">{x.summary.fusion.confidence.toFixed(2)}</td>
                  </tr>
                ))}
                {!exps.length && <tr><td colSpan={6} className="py-3 text-slate-500">No snapshots yet (save them from the Battlefield).</td></tr>}
              </tbody>
            </table>
          </div>
        </Panel>
      </div>
    </>
  );
}
