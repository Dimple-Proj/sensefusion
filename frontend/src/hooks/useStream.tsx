import { createContext, useContext, useEffect, useRef, useState, type ReactNode } from "react";
import type { EventItem, Frame, SystemInfo } from "../types/frame";
import { api } from "../services/api";

export interface HistoryPoint {
  tick: number;
  t: number;
  decision: string;
  confidence: number;
  abnormal: number;
  entropy: number;
  pred: string;
  truth: string;
  correct: number;
  vision_rel: number; audio_rel: number; vibration_rel: number;
  vision_c: number; audio_c: number; vibration_c: number;
  vision_trust: number; audio_trust: number; vibration_trust: number;
  vision_h: number; audio_h: number; vibration_h: number;
  [k: string]: number | string;
}

interface StreamState {
  frame: Frame | null;
  history: HistoryPoint[];
  events: EventItem[];
  connected: boolean;
  system: SystemInfo | null;
}

const Ctx = createContext<StreamState>({ frame: null, history: [], events: [], connected: false, system: null });
const MAX_HISTORY = 240;

export function StreamProvider({ children }: { children: ReactNode }) {
  const [frame, setFrame] = useState<Frame | null>(null);
  const [history, setHistory] = useState<HistoryPoint[]>([]);
  const [events, setEvents] = useState<EventItem[]>([]);
  const [connected, setConnected] = useState(false);
  const [system, setSystem] = useState<SystemInfo | null>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const lastTick = useRef<number>(-1);

  useEffect(() => {
    let stop = false;
    let retry: number | undefined;
    const loadSystem = () => api.system().then(setSystem).catch(() => { if (!stop) retry = window.setTimeout(loadSystem, 1500); });
    loadSystem();
    api.events(60).then((ev) => setEvents(ev as EventItem[])).catch(() => {});

    const connect = () => {
      const proto = location.protocol === "https:" ? "wss" : "ws";
      const ws = new WebSocket(`${proto}://${location.host}/ws/stream`);
      wsRef.current = ws;
      ws.onopen = () => setConnected(true);
      ws.onclose = () => {
        setConnected(false);
        if (!stop) window.setTimeout(connect, 1200);
      };
      ws.onmessage = (msg) => {
        const m = JSON.parse(msg.data);
        if (m.type !== "frame") return;
        const f: Frame = m.data;
        if (f.tick === lastTick.current) return;
        if (f.tick < lastTick.current) setHistory([]); // engine reset
        lastTick.current = f.tick;
        setFrame(f);
        const s = f.sensors;
        const pt: HistoryPoint = {
          tick: f.tick, t: f.sim_time_s, decision: f.fusion.decision, confidence: f.fusion.confidence,
          abnormal: f.fusion.abnormality_probability, entropy: f.fusion.entropy, pred: f.fusion.prediction,
          truth: f.evaluation_oracle.label, correct: f.fusion.prediction === f.evaluation_oracle.label ? 1 : 0,
          vision_rel: s.vision.reliability, audio_rel: s.audio.reliability, vibration_rel: s.vibration.reliability,
          vision_c: s.vision.contribution, audio_c: s.audio.contribution, vibration_c: s.vibration.contribution,
          vision_trust: s.vision.trust, audio_trust: s.audio.trust, vibration_trust: s.vibration.trust,
          vision_h: s.vision.health, audio_h: s.audio.health, vibration_h: s.vibration.health,
        };
        for (const [k, v] of Object.entries(f.fusion.probs)) pt[`p_${k}`] = v;
        for (const l of f.latent) { pt[`lat_${l.name}`] = l.estimate; pt[`lat_lo_${l.name}`] = l.interval[0]; pt[`lat_hi_${l.name}`] = l.interval[1]; pt[`gt_${l.name}`] = f.evaluation_oracle.latent[l.name]; }
        setHistory((h) => (h.length >= MAX_HISTORY ? [...h.slice(h.length - MAX_HISTORY + 1), pt] : [...h, pt]));
        if (f.events.length) setEvents((ev) => [...[...f.events].reverse(), ...ev].slice(0, 200));
      };
    };
    connect();
    return () => {
      stop = true;
      if (retry) clearTimeout(retry);
      wsRef.current?.close();
    };
  }, []);

  return <Ctx.Provider value={{ frame, history, events, connected, system }}>{children}</Ctx.Provider>;
}

export const useStream = () => useContext(Ctx);
