import { ReactFlow, Background, type Edge, type Node, Position, MarkerType } from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import { useMemo } from "react";
import type { Frame } from "../types/frame";
import { MODALITIES } from "../types/frame";
import { MOD_COLOR, MOD_LABEL, pct, pretty } from "./ui";

const nodeStyle = (border: string, bg = "#0f1620") => ({
  background: bg, border: `1px solid ${border}`, borderRadius: 8, color: "#e2e8f0", fontSize: 11, padding: 8, width: 170,
});

/** Live signal-flow graph: sensor -> encoder ensemble -> reliability gate -> fusion -> decision.
 *  Edge thickness = current fusion weight; dashed red = no data. */
export function FusionGraph({ f, height = 300 }: { f: Frame; height?: number }) {
  const { nodes, edges } = useMemo(() => {
    const nodes: Node[] = [];
    const edges: Edge[] = [];
    MODALITIES.forEach((m, i) => {
      const s = f.sensors[m];
      const y = 10 + i * 95;
      const dead = !s.present;
      nodes.push({
        id: `s-${m}`, position: { x: 0, y }, sourcePosition: Position.Right, targetPosition: Position.Left,
        data: { label: (
          <div className="text-left">
            <div className="font-semibold" style={{ color: MOD_COLOR[m] }}>{MOD_LABEL[m]}</div>
            <div className="text-[10px] text-slate-400">{s.lifecycle.state.toLowerCase()} · health {pct(s.health)}</div>
            {s.faults.length > 0 && <div className="text-[10px] text-rose-300">{s.faults.map((x) => pretty(x.type)).join(", ")}</div>}
          </div>) },
        style: nodeStyle(dead ? "#be123c" : s.lifecycle.state === "HEALTHY" ? "#1d2735" : "#b45309"),
      });
      nodes.push({
        id: `e-${m}`, position: { x: 230, y }, sourcePosition: Position.Right, targetPosition: Position.Left,
        data: { label: (
          <div className="text-left">
            <div className="font-semibold text-slate-200">{m} encoder ×5</div>
            <div className="text-[10px] text-slate-400">{dead ? "no input" : `reliability ${pct(s.reliability)} · MI ${s.uncertainty.epistemic.toFixed(3)}`}</div>
          </div>) },
        style: nodeStyle("#2a3646", dead ? "#0b1018" : "#0f1620"),
      });
      edges.push({ id: `se-${m}`, source: `s-${m}`, target: `e-${m}`, animated: !dead,
        style: { stroke: dead ? "#be123c" : MOD_COLOR[m], strokeDasharray: dead ? "4 4" : undefined, strokeWidth: 1.5 } });
      const w = s.contribution;
      edges.push({ id: `eg-${m}`, source: `e-${m}`, target: "gate", animated: !dead && w > 0.02,
        label: dead ? "absent (masked)" : `w=${w.toFixed(2)}`,
        labelStyle: { fill: "#94a3b8", fontSize: 10 }, labelBgStyle: { fill: "#0b1018" },
        style: { stroke: dead ? "#475569" : MOD_COLOR[m], strokeWidth: dead ? 1 : 1 + 9 * w, opacity: dead ? 0.5 : 0.35 + 0.65 * w,
          strokeDasharray: dead ? "4 4" : undefined },
        markerEnd: { type: MarkerType.ArrowClosed, color: dead ? "#475569" : MOD_COLOR[m] } });
    });
    nodes.push({ id: "gate", position: { x: 470, y: 105 }, targetPosition: Position.Left, sourcePosition: Position.Right,
      data: { label: (
        <div className="text-left">
          <div className="font-semibold text-cyan-300">Reliability-gated fusion</div>
          <div className="text-[10px] text-slate-400">{f.fusion.method} · T-scaled · conformal</div>
        </div>) }, style: nodeStyle("#0e7490", "#082f3a") });
    const dc = f.fusion.decision === "CONFIDENT" ? "#059669" : f.fusion.decision === "AMBIGUOUS" ? "#d97706" : "#e11d48";
    nodes.push({ id: "dec", position: { x: 700, y: 105 }, targetPosition: Position.Left,
      data: { label: (
        <div className="text-left">
          <div className="font-semibold capitalize" style={{ color: dc }}>{f.fusion.decision === "CONFIDENT" ? pretty(f.fusion.prediction) : pretty(f.fusion.decision).toLowerCase()}</div>
          <div className="text-[10px] text-slate-400">set {"{"}{f.fusion.conformal_set.map(pretty).join(", ")}{"}"}</div>
        </div>) }, style: nodeStyle(dc) });
    edges.push({ id: "gd", source: "gate", target: "dec", animated: true, style: { stroke: dc, strokeWidth: 2 },
      markerEnd: { type: MarkerType.ArrowClosed, color: dc } });
    return { nodes, edges };
  }, [f]);

  return (
    <div style={{ height }} className="rounded-md border border-ink-700 bg-ink-950">
      <ReactFlow nodes={nodes} edges={edges} fitView proOptions={{ hideAttribution: true }} nodesDraggable={false}
        nodesConnectable={false} elementsSelectable={false} zoomOnScroll={false} panOnDrag={false} preventScrolling={false}>
        <Background color="#1d2735" gap={18} />
      </ReactFlow>
    </div>
  );
}
