import clsx from "clsx";
import { Activity, AudioLines, Camera, type LucideIcon } from "lucide-react";
import type { ReactNode } from "react";
import type { Decision, LatentStatus, LifecycleState, Modality } from "../types/frame";

export const MOD_ICON: Record<Modality, LucideIcon> = { vision: Camera, audio: AudioLines, vibration: Activity };
export const MOD_LABEL: Record<Modality, string> = { vision: "Thermal camera", audio: "Microphone", vibration: "Accelerometer" };
export const MOD_COLOR: Record<Modality, string> = { vision: "#f472b6", audio: "#a78bfa", vibration: "#38bdf8" };

export const LIFE_STYLE: Record<LifecycleState, string> = {
  HEALTHY: "bg-emerald-500/15 text-emerald-300 border-emerald-500/40",
  DEGRADED: "bg-amber-500/15 text-amber-300 border-amber-500/40",
  UNAVAILABLE: "bg-rose-500/15 text-rose-300 border-rose-500/40",
  RECOVERING: "bg-sky-500/15 text-sky-300 border-sky-500/40",
  RECALIBRATED: "bg-teal-500/15 text-teal-300 border-teal-500/40",
};

export const DECISION_STYLE: Record<Decision, { cls: string; label: string; hint: string }> = {
  CONFIDENT: { cls: "border-emerald-500/50 bg-emerald-500/10 text-emerald-200", label: "Trustworthy estimate",
    hint: "Singleton conformal set and calibrated probability above the validated threshold." },
  AMBIGUOUS: { cls: "border-amber-500/50 bg-amber-500/10 text-amber-200", label: "Ambiguous — candidate set reported",
    hint: "Remaining evidence cannot separate a small set of conditions." },
  INSUFFICIENT_EVIDENCE: { cls: "border-orange-500/50 bg-orange-500/10 text-orange-200", label: "Insufficient evidence — abstaining",
    hint: "Prediction set too large: the system will not guess." },
  NO_EVIDENCE: { cls: "border-rose-500/60 bg-rose-500/10 text-rose-200", label: "No usable sensors — estimate unreliable",
    hint: "Every modality is unavailable or untrusted." },
};

export const STATUS_STYLE: Record<LatentStatus, string> = {
  OBSERVED: "text-cyan-300 border-cyan-400/50 bg-cyan-400/10",
  INFERRED: "text-amber-300 border-amber-400/50 bg-amber-400/10",
  UNAVAILABLE: "text-slate-400 border-slate-500/50 bg-slate-500/10 border-dashed",
};

export function Panel({ title, right, children, className }: { title?: ReactNode; right?: ReactNode; children: ReactNode; className?: string }) {
  return (
    <section className={clsx("panel flex flex-col", className)}>
      {(title || right) && (
        <header className="flex items-center justify-between gap-2 border-b border-white/[0.05] px-4 py-2.5">
          <h2 className="panel-title">{title}</h2>
          <div className="flex items-center gap-2">{right}</div>
        </header>
      )}
      <div className="flex-1 p-4">{children}</div>
    </section>
  );
}

export function Pill({ children, className }: { children: ReactNode; className?: string }) {
  return <span className={clsx("inline-flex items-center gap-1 rounded border px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wide", className)}>{children}</span>;
}

export function Meter({ value, color = "#22d3ee", className }: { value: number; color?: string; className?: string }) {
  const v = Math.max(0, Math.min(1, value || 0));
  return (
    <div className={clsx("h-1.5 w-full overflow-hidden rounded-full bg-ink-700", className)}>
      <div className="h-full rounded-full transition-all duration-500" style={{ width: `${v * 100}%`, background: color }} />
    </div>
  );
}

export const pct = (x: number | null | undefined, d = 0) => (x === null || x === undefined ? "—" : `${(x * 100).toFixed(d)}%`);
export const f3 = (x: number | null | undefined, d = 3) => (x === null || x === undefined ? "—" : x.toFixed(d));
export const pretty = (s: string) => s.replace(/_/g, " ");

export function relColor(v: number) {
  if (v >= 0.75) return "#34d399";
  if (v >= 0.5) return "#a3e635";
  if (v >= 0.3) return "#fbbf24";
  return "#fb7185";
}

export function Empty({ children }: { children: ReactNode }) {
  return <div className="flex h-full min-h-[80px] items-center justify-center text-xs text-slate-500">{children}</div>;
}

export function KV({ k, v, mono = true }: { k: ReactNode; v: ReactNode; mono?: boolean }) {
  return (
    <div className="flex items-center justify-between gap-3 py-0.5 text-xs">
      <span className="text-slate-400">{k}</span>
      <span className={clsx(mono && "num", "text-slate-200")}>{v}</span>
    </div>
  );
}
