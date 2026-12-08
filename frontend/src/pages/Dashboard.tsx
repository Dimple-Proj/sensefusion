import { Area, AreaChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { PageHeader } from "../App";
import { DecisionCard, EventFeed, LatentTable, ProbBars, SensorStatusCard } from "../components/domain";
import { FusionGraph } from "../components/FusionGraph";
import { Empty, Panel, Pill, pct, pretty } from "../components/ui";
import { useStream } from "../hooks/useStream";
import { MODALITIES } from "../types/frame";
import { ControlBar } from "../features/ControlBar";

export default function Dashboard() {
  const { frame: f, history, events } = useStream();
  if (!f) return <><PageHeader title="Operations Dashboard" sub="Waiting for the live stream…" /><Empty>Start the backend: <code className="mx-1">python backend/main.py</code></Empty></>;
  const alerts = events.filter((e) => ["alert", "abstention", "sensor_lost", "sensor_degraded", "reference_deviation"].includes(e.kind)).slice(0, 6);
  const o = f.evaluation_oracle;
  return (
    <>
      <PageHeader title="Operations Dashboard" sub="Overall machine state, sensor health and live alerts" right={<ControlBar />} />
      <div className="grid grid-cols-12 gap-5 px-8 py-6">
        <div className="col-span-12 xl:col-span-8"><DecisionCard f={f} /></div>
        <Panel className="col-span-12 xl:col-span-4" title="Sensor availability">
          <div className="grid grid-cols-3 gap-2 text-center">
            {MODALITIES.map((m) => {
              const s = f.sensors[m];
              return (
                <div key={m} className="rounded-lg border border-white/[0.06] bg-white/[0.03] p-2.5">
                  <div className="text-[10px] uppercase text-slate-500">{m}</div>
                  <div className={s.present ? "text-emerald-300" : "text-rose-300"}>{s.present ? "online" : "offline"}</div>
                  <div className="num text-[10px] text-slate-400">rel {pct(s.reliability)}</div>
                </div>
              );
            })}
          </div>
          {f.missing_information.length > 0 && (
            <div className="mt-3 rounded border border-dashed border-slate-600 p-2 text-[11px] text-slate-400">
              Cannot currently estimate: <span className="text-slate-200">{f.missing_information.map(pretty).join(", ")}</span>
            </div>
          )}
          <div className="mt-3 rounded border border-violet-500/30 bg-violet-500/5 p-2 text-[11px] text-violet-200" title={o.note}>
            Evaluation oracle (sim ground truth, never a model input): <b className="capitalize">{pretty(o.label)}</b>
            {o.rolling_accuracy && <span className="num ml-2 text-violet-300/80">rolling acc {pct(o.rolling_accuracy.accuracy)} · coverage {pct(o.rolling_accuracy.coverage)}</span>}
          </div>
        </Panel>

        <div className="col-span-12 grid grid-cols-1 gap-3 md:grid-cols-3">
          {MODALITIES.map((m) => <SensorStatusCard key={m} m={m} s={f.sensors[m]} />)}
        </div>

        <Panel className="col-span-12 xl:col-span-7" title="Signal flow (live)"><FusionGraph f={f} height={290} /></Panel>
        <Panel className="col-span-12 xl:col-span-5" title="Fault probability (calibrated)">
          <ProbBars probs={f.fusion.probs} set={f.fusion.conformal_set} />
        </Panel>

        <Panel className="col-span-12 xl:col-span-7" title="Inferred environmental state">
          <LatentTable latent={f.latent} />
        </Panel>
        <Panel className="col-span-12 xl:col-span-5" title="Active alerts" right={<Pill className="border-ink-600 text-slate-400">{alerts.length}</Pill>}>
          {alerts.length ? <EventFeed events={alerts} /> : <div className="text-xs text-slate-500">No active alerts.</div>}
        </Panel>

        <Panel className="col-span-12 xl:col-span-7" title="Abnormality probability & uncertainty (last 2 min)">
          <ResponsiveContainer width="100%" height={180}>
            <AreaChart data={history} margin={{ left: -20, right: 8, top: 6 }}>
              <CartesianGrid stroke="#1d2735" vertical={false} />
              <XAxis dataKey="t" tick={{ fontSize: 10, fill: "#64748b" }} tickFormatter={(v) => `${Math.round(v)}s`} />
              <YAxis tick={{ fontSize: 10, fill: "#64748b" }} domain={[0, 2]} />
              <Tooltip contentStyle={{ background: "#0b1018", border: "1px solid #2a3646", fontSize: 11 }} />
              <Area type="monotone" dataKey="abnormal" name="P(abnormal)" stroke="#fb7185" fill="#fb7185" fillOpacity={0.12} isAnimationActive={false} />
              <Area type="monotone" dataKey="entropy" name="entropy (nats)" stroke="#f59e0b" fill="#f59e0b" fillOpacity={0.08} isAnimationActive={false} />
            </AreaChart>
          </ResponsiveContainer>
        </Panel>
        <Panel className="col-span-12 xl:col-span-5" title="Recent events">
          <div className="max-h-[180px] overflow-y-auto"><EventFeed events={events} max={30} /></div>
        </Panel>
      </div>
    </>
  );
}
