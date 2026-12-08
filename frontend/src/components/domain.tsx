import clsx from "clsx";
import { AlertTriangle, CheckCircle2, CircleHelp, Ban, Eye, Brain, EyeOff } from "lucide-react";
import type { EventItem, Frame, LatentVar, Modality, SensorFrame } from "../types/frame";
import { DECISION_STYLE, LIFE_STYLE, MOD_COLOR, MOD_ICON, MOD_LABEL, Meter, Pill, STATUS_STYLE, f3, pct, pretty, relColor } from "./ui";

export function SensorStatusCard({ m, s, compact = false }: { m: Modality; s: SensorFrame; compact?: boolean }) {
  const Icon = MOD_ICON[m];
  const st = s.lifecycle.state;
  return (
    <div className={clsx("rounded-md border bg-ink-850 p-2.5 transition", st === "UNAVAILABLE" ? "border-rose-500/30" : "border-ink-700")}>
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2">
          <Icon size={16} style={{ color: MOD_COLOR[m] }} />
          <div>
            <div className="text-xs font-semibold text-slate-100">{MOD_LABEL[m]}</div>
            <div className="text-[10px] uppercase tracking-wide text-slate-500">{m}</div>
          </div>
        </div>
        <Pill className={LIFE_STYLE[st]}>{st}</Pill>
      </div>
      <div className={clsx("mt-2 grid gap-x-3 gap-y-1.5", compact ? "grid-cols-2" : "grid-cols-2")}>
        <Metric label="Health" v={s.health} title="P(signal nominal | quality indicators) — learned, isotonic-calibrated" />
        <Metric label="Reliability" v={s.reliability} title="P(this modality's own prediction is correct) — learned, isotonic-calibrated" />
        <Metric label="Fusion weight" v={s.contribution} color={MOD_COLOR[m]} title="Normalised learned gate weight x recovery trust" />
        <Metric label="Trust" v={s.trust} color="#60a5fa" title="Recovery trust ramp (1 = fully reintegrated)" />
      </div>
      {!compact && (
        <div className="mt-2 flex flex-wrap gap-1">
          {s.faults.map((f) => (
            <Pill key={f.id} className="border-rose-500/40 bg-rose-500/10 text-rose-200">
              {pretty(f.type)} {f.effective_severity.toFixed(2)}
            </Pill>
          ))}
          {s.staleness_s > 0 && <Pill className="border-amber-500/40 text-amber-200">stale {s.staleness_s.toFixed(1)}s</Pill>}
        </div>
      )}
    </div>
  );
}

function Metric({ label, v, color, title }: { label: string; v: number; color?: string; title?: string }) {
  return (
    <div title={title}>
      <div className="flex justify-between text-[10px] text-slate-400">
        <span>{label}</span>
        <span className="num text-slate-200">{pct(v)}</span>
      </div>
      <Meter value={v} color={color || relColor(v)} />
    </div>
  );
}

export function DecisionCard({ f }: { f: Frame }) {
  const d = DECISION_STYLE[f.fusion.decision];
  const Icon = f.fusion.decision === "CONFIDENT" ? CheckCircle2 : f.fusion.decision === "AMBIGUOUS" ? CircleHelp
    : f.fusion.decision === "NO_EVIDENCE" ? Ban : AlertTriangle;
  const abnormal = f.fusion.prediction !== "normal";
  return (
    <div className={clsx("rounded-lg border p-4", d.cls)}>
      <div className="flex items-start justify-between gap-4">
        <div>
          <div className="text-[11px] font-semibold uppercase tracking-[0.14em] opacity-80">Inferred machine state</div>
          <div className={clsx("mt-1 text-3xl font-semibold capitalize", f.fusion.decision === "CONFIDENT" ? (abnormal ? "text-rose-200" : "text-emerald-100") : "")}>
            {f.fusion.decision === "NO_EVIDENCE" ? "Unknown" : f.fusion.decision === "CONFIDENT" ? pretty(f.fusion.prediction)
              : f.fusion.conformal_set.map(pretty).join(" / ")}
          </div>
          <div className="mt-1 flex items-center gap-1.5 text-sm"><Icon size={15} /> {d.label}</div>
          <div className="mt-1 text-[11px] opacity-70">{d.hint}</div>
        </div>
        <div className="grid min-w-[180px] grid-cols-2 gap-x-4 gap-y-1 text-xs">
          <span className="opacity-70">Calibrated p</span><span className="num text-right">{pct(f.fusion.confidence, 1)}</span>
          <span className="opacity-70">90% set size</span><span className="num text-right">{f.fusion.conformal_set.length}</span>
          <span className="opacity-70">Entropy</span><span className="num text-right">{f3(f.fusion.entropy, 2)} nats</span>
          <span className="opacity-70">P(abnormal)</span><span className="num text-right">{pct(f.fusion.abnormality_probability, 1)}</span>
          <span className="opacity-70">Usable sensors</span><span className="num text-right">{f.fusion.n_effective_modalities}/3</span>
        </div>
      </div>
    </div>
  );
}

export function ProbBars({ probs, set, truth }: { probs: Record<string, number>; set?: string[]; truth?: string }) {
  const entries = Object.entries(probs);
  return (
    <div className="space-y-1.5">
      {entries.map(([k, v]) => {
        const inSet = set?.includes(k);
        return (
          <div key={k} className="grid grid-cols-[110px_1fr_48px] items-center gap-2 text-xs">
            <span className={clsx("truncate capitalize", inSet ? "text-slate-100" : "text-slate-500")}>
              {pretty(k)} {truth === k && <span className="text-[9px] text-violet-300" title="simulation ground truth (evaluation only)">◆</span>}
            </span>
            <div className="relative h-3 rounded-sm bg-ink-700">
              <div className={clsx("h-full rounded-sm transition-all duration-500", inSet ? "bg-cyan-400/80" : "bg-slate-500/60")} style={{ width: `${v * 100}%` }} />
            </div>
            <span className="num text-right text-slate-300">{(v * 100).toFixed(1)}</span>
          </div>
        );
      })}
      {set && <div className="pt-1 text-[10px] text-slate-500"><span className="mr-1 inline-block h-2 w-2 rounded-sm bg-cyan-400/80" />in 90% conformal prediction set{truth && <span className="ml-3 text-violet-300">◆ ground truth (evaluation only)</span>}</div>}
    </div>
  );
}

const STATUS_ICON = { OBSERVED: Eye, INFERRED: Brain, UNAVAILABLE: EyeOff };

export function LatentTable({ latent, oracle }: { latent: LatentVar[]; oracle?: Record<string, number> }) {
  return (
    <div className="space-y-2">
      {latent.map((l) => {
        const I = STATUS_ICON[l.status];
        return (
          <div key={l.name} className="grid grid-cols-[130px_1fr_120px] items-center gap-3">
            <div>
              <div className="text-xs capitalize text-slate-200">{pretty(l.name)}</div>
              <div className="truncate text-[10px] text-slate-500" title={l.basis}>{l.basis}</div>
            </div>
            <div className="relative h-5 rounded bg-ink-800">
              {l.status !== "UNAVAILABLE" && (
                <div className={clsx("absolute top-1 h-3 rounded-sm", l.status === "OBSERVED" ? "bg-cyan-400/30" : "hatch")}
                  style={{ left: `${l.interval[0] * 100}%`, width: `${Math.max(1, (l.interval[1] - l.interval[0]) * 100)}%` }} />
              )}
              {l.status === "UNAVAILABLE" && <div className="absolute inset-y-1 left-0 right-0 rounded-sm border border-dashed border-slate-600" />}
              {l.status !== "UNAVAILABLE" && (
                <div className={clsx("absolute top-0 h-5 w-0.5", l.status === "OBSERVED" ? "bg-cyan-300" : "bg-amber-300")} style={{ left: `${l.estimate * 100}%` }} />
              )}
              {oracle && <div className="absolute -top-0.5 h-6 w-0.5 bg-violet-400/80" style={{ left: `${oracle[l.name] * 100}%` }} title="ground truth (evaluation only)" />}
            </div>
            <div className="flex items-center justify-end gap-2">
              <span className="num text-xs text-slate-300">{l.status === "UNAVAILABLE" ? "—" : `${l.estimate.toFixed(2)} ±${l.half_width.toFixed(2)}`}</span>
              <Pill className={STATUS_STYLE[l.status]}><I size={10} />{l.status}</Pill>
            </div>
          </div>
        );
      })}
      <div className="flex gap-4 pt-1 text-[10px] text-slate-500">
        <span><span className="mr-1 inline-block h-2 w-3 rounded-sm bg-cyan-400/40" />observed (direct healthy sensor)</span>
        <span><span className="hatch mr-1 inline-block h-2 w-3 rounded-sm" />inferred (other modalities / history)</span>
        <span>bars = calibrated 90% interval</span>
        {oracle && <span className="text-violet-300">| = ground truth (evaluation only)</span>}
      </div>
    </div>
  );
}

const EV_COLOR: Record<string, string> = {
  fault_injected: "text-rose-300", fault_removed: "text-emerald-300", sensor_lost: "text-rose-300",
  sensor_reconnected: "text-sky-300", sensor_reintegrated: "text-teal-300", recalibration: "text-teal-300",
  alert: "text-orange-300", abstention: "text-amber-300", sensor_degraded: "text-amber-300",
  reference_deviation: "text-amber-300", sensor_healthy: "text-emerald-300",
};

export function EventFeed({ events, max = 40 }: { events: EventItem[]; max?: number }) {
  if (!events.length) return <div className="text-xs text-slate-500">No events yet.</div>;
  return (
    <ul className="space-y-1 text-xs">
      {events.slice(0, max).map((e, i) => (
        <li key={`${e.tick}-${i}-${e.kind}`} className="flex gap-2">
          <span className="num w-12 shrink-0 text-right text-slate-500">t{e.tick}</span>
          <span className={clsx("w-28 shrink-0 truncate font-medium", EV_COLOR[e.kind] || "text-slate-400")}>{pretty(e.kind)}</span>
          <span className="text-slate-300">{e.message}</span>
        </li>
      ))}
    </ul>
  );
}
