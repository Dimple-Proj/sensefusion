export type Modality = "vision" | "audio" | "vibration";
export const MODALITIES: Modality[] = ["vision", "audio", "vibration"];

export type LifecycleState = "HEALTHY" | "DEGRADED" | "UNAVAILABLE" | "RECOVERING" | "RECALIBRATED";
export type Decision = "CONFIDENT" | "AMBIGUOUS" | "INSUFFICIENT_EVIDENCE" | "NO_EVIDENCE";
export type LatentStatus = "OBSERVED" | "INFERRED" | "UNAVAILABLE";

export interface ActiveFault {
  id: string;
  modality: Modality;
  type: string;
  severity: number;
  effective_severity: number;
  ramp_s: number;
  duration_s: number | null;
  start_tick: number;
  age_s: number;
}

export interface Lifecycle {
  modality: Modality;
  state: LifecycleState;
  trust: number;
  pass_streak: number;
  correction: number;
  recalibrated: boolean;
  checks: Record<string, boolean | number>;
  discrepancy: { z?: Record<string, number>; predicted?: Record<string, number>; observed?: Record<string, number> };
  reconnect_tick: number | null;
  outage_start: number | null;
}

export interface SensorViz {
  features: Record<string, number> | null;
  frame?: number[];
  shape?: number[];
  waveform?: (number | null)[];
  logmel?: number[];
  logmel_shape?: number[];
  spectrum?: number[];
  spectrum_hz_per_bin?: number;
}

export interface SensorFrame {
  present: boolean;
  lifecycle: Lifecycle;
  health: number;
  reliability: number;
  contribution: number;
  influence: number;
  trust: number;
  staleness_s: number;
  quality: Record<string, number>;
  uncertainty: { entropy: number; epistemic: number };
  prediction: Record<string, number> | null;
  faults: ActiveFault[];
  viz: SensorViz;
}

export interface LatentVar {
  name: string;
  estimate: number;
  interval: [number, number];
  half_width: number;
  status: LatentStatus;
  basis: string;
  supporting: Modality[];
}

export interface EventItem {
  tick: number;
  kind: string;
  modality: Modality | null;
  message: string;
  data?: Record<string, unknown>;
  ts?: number;
  id?: number;
}

export interface Frame {
  tick: number;
  sim_time_s: number;
  latency_ms: number;
  sensors: Record<Modality, SensorFrame>;
  fusion: {
    method: string;
    probs: Record<string, number>;
    prediction: string;
    confidence: number;
    conformal_set: string[];
    decision: Decision;
    trustworthy: boolean;
    entropy: number;
    n_effective_modalities: number;
    abnormality_probability: number;
  };
  temporal_belief: Record<string, number>;
  latent: LatentVar[];
  missing_information: string[];
  faults: ActiveFault[];
  events: EventItem[];
  evaluation_oracle: {
    note: string;
    label: string;
    latent: Record<string, number>;
    active_faults: string[];
    condition_target: string;
    mode: string;
    rolling_accuracy: { window_ticks: number; accuracy: number; coverage: number; selective_accuracy: number | null } | null;
  };
  control: { running: boolean; speed: number; mode: string; condition: string };
}

export interface SystemInfo {
  classes: string[];
  modalities: Modality[];
  latent_vars: string[];
  fault_types: string[];
  seed: number;
  selected_fusion: string;
  temperature: number;
  conformal_alpha: number;
  conformal_qhat: Record<string, number>;
  abstention_tau: number;
  latent_r2: Record<Modality, number[]>;
  ood_threshold: Record<Modality, number>;
  selection: Record<string, Record<string, number>>;
  encoders: Record<Modality, Record<string, unknown>> | null;
  scenarios: Record<string, string>;
  tick_seconds: number;
}
