import { useEffect, useRef } from "react";
import { Line, LineChart, ResponsiveContainer, XAxis, YAxis, Area, AreaChart, Tooltip } from "recharts";

// inferno-like colormap stops
const INFERNO = [[0, 0, 4], [40, 11, 84], [101, 21, 110], [159, 42, 99], [212, 72, 66], [245, 125, 21], [250, 193, 39], [252, 255, 164]];
const VIRIDIS = [[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]];

function cmap(v: number, stops: number[][]) {
  const x = Math.max(0, Math.min(1, v / 255)) * (stops.length - 1);
  const i = Math.floor(x), t = x - i;
  const a = stops[i], b = stops[Math.min(i + 1, stops.length - 1)];
  return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
}

/** Draws a uint8 matrix (-1 = missing) onto a canvas with a colormap. Missing values are hatched grey. */
export function MatrixCanvas({ data, h, w, kind = "inferno", className }: { data?: number[]; h: number; w: number; kind?: "inferno" | "viridis"; className?: string }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const c = ref.current;
    if (!c || !data) return;
    const ctx = c.getContext("2d")!;
    const img = ctx.createImageData(w, h);
    const stops = kind === "inferno" ? INFERNO : VIRIDIS;
    for (let i = 0; i < h * w; i++) {
      const v = data[i];
      let r, g, b;
      if (v < 0) {
        const y = Math.floor(i / w), x = i % w;
        const s = (x + y) % 4 < 2 ? 70 : 40;
        r = g = b = s;
      } else [r, g, b] = cmap(v, stops);
      img.data[i * 4] = r; img.data[i * 4 + 1] = g; img.data[i * 4 + 2] = b; img.data[i * 4 + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  }, [data, h, w, kind]);
  return <canvas ref={ref} width={w} height={h} className={className} style={{ imageRendering: "pixelated" }} />;
}

export function Waveform({ data, color, height = 90 }: { data?: (number | null)[]; color: string; height?: number }) {
  if (!data) return null;
  const pts = data.map((y, i) => ({ i, y }));
  return (
    <ResponsiveContainer width="100%" height={height}>
      <LineChart data={pts} margin={{ top: 4, right: 4, bottom: 0, left: 0 }}>
        <YAxis hide domain={["auto", "auto"]} />
        <XAxis hide dataKey="i" />
        <Line type="linear" dataKey="y" stroke={color} dot={false} strokeWidth={1} isAnimationActive={false} connectNulls={false} />
      </LineChart>
    </ResponsiveContainer>
  );
}

export function Spectrum({ data, hzPerBin = 8, color, height = 110 }: { data?: number[]; hzPerBin?: number; color: string; height?: number }) {
  if (!data) return null;
  const pts = data.map((db, i) => ({ hz: i * hzPerBin, db }));
  return (
    <ResponsiveContainer width="100%" height={height}>
      <AreaChart data={pts} margin={{ top: 4, right: 6, bottom: 0, left: -18 }}>
        <XAxis dataKey="hz" tick={{ fontSize: 9, fill: "#64748b" }} tickFormatter={(v) => `${v}`} interval={63} />
        <YAxis tick={{ fontSize: 9, fill: "#64748b" }} domain={[-120, 0]} />
        <Tooltip contentStyle={{ background: "#0b1018", border: "1px solid #2a3646", fontSize: 11 }} formatter={(v: number) => `${v.toFixed(1)} dB`} labelFormatter={(l) => `${l} Hz`} />
        <Area type="monotone" dataKey="db" stroke={color} fill={color} fillOpacity={0.15} strokeWidth={1} isAnimationActive={false} />
      </AreaChart>
    </ResponsiveContainer>
  );
}
