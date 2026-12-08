import type { SystemInfo } from "../types/frame";

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  const r = await fetch(path, {
    ...init,
    headers: { "Content-Type": "application/json", ...(init?.headers || {}) },
  });
  if (!r.ok) {
    const txt = await r.text();
    throw new Error(`${r.status}: ${txt}`);
  }
  return r.json() as Promise<T>;
}

const post = <T,>(path: string, body?: unknown) =>
  req<T>(path, { method: "POST", body: body === undefined ? undefined : JSON.stringify(body) });

export const api = {
  system: () => req<SystemInfo>("/api/system"),
  control: (body: { running?: boolean; speed?: number; condition?: string; reset?: boolean; validated_recovery?: boolean }) =>
    post("/api/sim/control", body),
  addFault: (body: { modality: string; type: string; severity: number; ramp_s?: number; duration_s?: number | null }) =>
    post("/api/faults", body),
  removeFault: (id: string) => req(`/api/faults/${id}`, { method: "DELETE" }),
  restore: (m: string) => post(`/api/sensors/${m}/restore`),
  restoreAll: () => post("/api/sensors/restore_all"),
  recalibrate: (m: string) => post(`/api/sensors/${m}/recalibrate`),
  scenario: (name: string) => post(`/api/scenarios/${name}`),
  events: (limit = 100) => req<any[]>(`/api/events?limit=${limit}`),
  recoveries: () => req<{ records: any[]; lifecycle: any[] }>("/api/recoveries"),
  snapshot: (name: string, notes?: string) => post<{ id: number }>("/api/experiments", { name, notes }),
  experiments: () => req<any[]>("/api/experiments"),
  benchmarks: () => req<any>("/api/benchmarks"),
  recoveryBench: () => req<any>("/api/benchmarks/recovery"),
};
