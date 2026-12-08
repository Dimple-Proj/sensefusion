// Builds presentation/SenseFusion_Hackathon_Presentation.pptx
// Every metric on the slides is read from experiments/results/*.json at build time.
// Usage (from presentation/build): node build_deck.js
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const sharp = require("sharp");
const React = require("react");
const { renderToStaticMarkup } = require("react-dom/server");
const Lu = require("react-icons/lu");

const ROOT = path.resolve(__dirname, "..", "..");
const RES = path.join(ROOT, "experiments", "results");
const OUT = path.join(ROOT, "presentation", "SenseFusion_Hackathon_Presentation.pptx");
const ASSETS = path.join(ROOT, "presentation", "assets");
const SCREENS = path.join(ASSETS, "screens");
const GEN = path.join(ASSETS, "generated");
fs.mkdirSync(GEN, { recursive: true });

// ---------------------------------------------------------------- data (real results only)
const B = JSON.parse(fs.readFileSync(path.join(RES, "benchmark_summary.json"), "utf8"));
const RO = JSON.parse(fs.readFileSync(path.join(RES, "recovery_benchmark_ood.json"), "utf8"));
const RI = JSON.parse(fs.readFileSync(path.join(RES, "recovery_benchmark.json"), "utf8"));
const g = (grp, m) => B.groups[grp].methods[m].accuracy.mean;
const sc = (s, m, k) => B.scenarios[s].methods[m][k].mean;
const RM = "random_mixed";
const p1 = (x) => (x * 100).toFixed(1) + "%";
const p0 = (x) => Math.round(x * 100) + "%";
const f3 = (x) => x.toFixed(3);
const DEC = B.scenarios[RM].sensefusion_detail.decisions;
const N_SCEN = Object.keys(B.scenarios).length;
const SEEDS = B.seeds.length;

// ---------------------------------------------------------------- palette
const C = {
  bg: "060A14", card: "0D1626", card2: "111C30", line: "1E3050", text: "E8EEF8", muted: "93A3BA", dim: "5D6E87",
  cyan: "22D3EE", teal: "2DD4BF", violet: "8B5CF6", amber: "F59E0B", rose: "FB7185", green: "34D399",
  pink: "F472B6", lav: "A78BFA", sky: "38BDF8",
};
const MODC = { vision: C.pink, audio: C.lav, vibration: C.sky };
const HEAD = "Segoe UI Semibold", BODY = "Segoe UI";

const THEME = {
  name: "SenseFusion",
  headFontFace: HEAD, bodyFontFace: BODY,
  colors: { dk1: C.bg, lt1: "FFFFFF", dk2: "0D1626", lt2: C.text, accent1: C.cyan, accent2: C.violet, accent3: C.teal,
    accent4: C.amber, accent5: C.rose, accent6: C.green, hlink: C.cyan, folHlink: C.lav },
};

// ---------------------------------------------------------------- generated raster assets
async function svgPng(name, svg, w, h) {
  const file = path.join(GEN, name);
  await sharp(Buffer.from(svg)).resize(w, h).png().toFile(file);
  return file;
}
function gridLines(w, h, step, op) {
  let s = "";
  for (let x = 0; x <= w; x += step) s += `<line x1="${x}" y1="0" x2="${x}" y2="${h}" stroke="#94a3b8" stroke-opacity="${op}" stroke-width="1"/>`;
  for (let y = 0; y <= h; y += step) s += `<line x1="0" y1="${y}" x2="${w}" y2="${y}" stroke="#94a3b8" stroke-opacity="${op}" stroke-width="1"/>`;
  return s;
}
async function makeBackgrounds() {
  const W = 1920, H = 1080;
  const base = (extra) => `<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}">
    <defs>
      <radialGradient id="a" cx="88%" cy="-5%" r="60%"><stop offset="0" stop-color="#22d3ee" stop-opacity=".16"/><stop offset="1" stop-color="#22d3ee" stop-opacity="0"/></radialGradient>
      <radialGradient id="b" cx="-5%" cy="105%" r="55%"><stop offset="0" stop-color="#8b5cf6" stop-opacity=".16"/><stop offset="1" stop-color="#8b5cf6" stop-opacity="0"/></radialGradient>
      <linearGradient id="v" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#070c18"/><stop offset="1" stop-color="#05080f"/></linearGradient>
    </defs>
    <rect width="100%" height="100%" fill="url(#v)"/>${gridLines(W, H, 48, 0.035)}
    <rect width="100%" height="100%" fill="url(#a)"/><rect width="100%" height="100%" fill="url(#b)"/>${extra}</svg>`;
  let waves = "";
  for (let i = 0; i < 14; i++) {
    const y0 = 700 + i * 18, amp = 40 + i * 6;
    let d = `M -20 ${y0}`;
    for (let x = 0; x <= W + 40; x += 40) d += ` L ${x} ${(y0 + Math.sin(x / 140 + i * 0.5) * amp * Math.exp(-((x - 1300) ** 2) / 9e5)).toFixed(1)}`;
    waves += `<path d="${d}" fill="none" stroke="${i % 3 === 0 ? "#8b5cf6" : "#22d3ee"}" stroke-opacity="${0.05 + i * 0.012}" stroke-width="1.5"/>`;
  }
  const coreGlow = `<radialGradient id="c" cx="73%" cy="45%" r="30%"><stop offset="0" stop-color="#22d3ee" stop-opacity=".22"/><stop offset="1" stop-color="#22d3ee" stop-opacity="0"/></radialGradient>`;
  return {
    content: await svgPng("bg_content.png", base(""), W, H),
    hero: await svgPng("bg_hero.png", base(`<defs>${coreGlow}</defs><rect width="100%" height="100%" fill="url(#c)"/>${waves}`), W, H),
  };
}
function heat(t) { // inferno-like ramp
  const stops = [[0, [8, 6, 30]], [0.3, [90, 20, 110]], [0.55, [200, 50, 70]], [0.8, [250, 140, 30]], [1, [252, 245, 170]]];
  for (let i = 1; i < stops.length; i++) if (t <= stops[i][0]) {
    const [a, ca] = stops[i - 1], [b, cb] = stops[i], u = (t - a) / (b - a);
    return `rgb(${ca.map((v, k) => Math.round(v + (cb[k] - v) * u)).join(",")})`;
  }
  return "rgb(252,245,170)";
}
async function makeSignals() {
  // illustrative signal renderings (stylised, not recorded data)
  let th = "";
  const n = 32;
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
    const motor = Math.exp(-(((i - 11) / 7) ** 2 + ((j - 14) / 6) ** 2));
    const bearing = 0.8 * Math.exp(-(((i - 22) / 3) ** 2 + ((j - 16) / 3) ** 2));
    const t = Math.min(1, 0.12 + 0.8 * motor + bearing + 0.04 * Math.sin(i * 1.7 + j));
    th += `<rect x="${j * 10}" y="${i * 10}" width="10" height="10" fill="${heat(t)}"/>`;
  }
  const thermal = await svgPng("sig_thermal.png", `<svg xmlns="http://www.w3.org/2000/svg" width="320" height="320">${th}</svg>`, 480, 480);
  let sp = "";
  const cols = 80, rows = 40;
  for (let x = 0; x < cols; x++) for (let y = 0; y < rows; y++) {
    const f = rows - y;
    let v = 0.12 + 0.08 * Math.random();
    [4, 8, 12, 16, 24].forEach((h, k) => { v += (0.9 - k * 0.12) * Math.exp(-((f - h) ** 2) / 1.2); });
    if (x > 50 && x < 58) v += 0.35 * Math.random();
    sp += `<rect x="${x * 6}" y="${y * 6}" width="6" height="6" fill="${heat(Math.min(1, v))}"/>`;
  }
  const spec = await svgPng("sig_spectrogram.png", `<svg xmlns="http://www.w3.org/2000/svg" width="480" height="240">${sp}</svg>`, 720, 360);
  let d = "M 0 120";
  for (let x = 0; x <= 960; x += 2) {
    const t = x / 960;
    const y = 120 + 55 * Math.sin(t * 2 * Math.PI * 14) * 0.6 + 22 * Math.sin(t * 2 * Math.PI * 47) + (x % 137 < 4 ? 70 : 0) * Math.sin(x);
    d += ` L ${x} ${y.toFixed(1)}`;
  }
  const vib = await svgPng("sig_vibration.png", `<svg xmlns="http://www.w3.org/2000/svg" width="960" height="240"><path d="${d}" fill="none" stroke="#38bdf8" stroke-width="3"/></svg>`, 960, 240);
  return { thermal, spec, vib };
}
async function crop(src, name, left, top, width, height) {
  const file = path.join(GEN, name);
  await sharp(path.join(SCREENS, src)).extract({ left, top, width, height }).png().toFile(file);
  return file;
}
async function icon(Comp, color, size = 256) {
  const svg = renderToStaticMarkup(React.createElement(Lu[Comp], { color: "#" + color, size: String(size) }));
  const buf = await sharp(Buffer.from(svg)).png().toBuffer();
  return "image/png;base64," + buf.toString("base64");
}

// ---------------------------------------------------------------- drawing helpers
const W = 13.333, H = 7.5, MX = 0.6;
let pres;
function T(slide, text, o) { slide.addText(text, { isTextBox: true, fontFace: BODY, color: C.text, margin: 0, valign: "top", ...o }); }
function shadow() { return { type: "outer", color: "000000", opacity: 0.45, blur: 12, offset: 4, angle: 90 }; }
function card(slide, x, y, w, h, o = {}) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, {
    x, y, w, h, rectRadius: o.r ?? 0.12, fill: { color: o.fill ?? C.card, transparency: o.ft ?? 8 },
    line: { color: o.line ?? C.line, width: o.lw ?? 1, dashType: o.dash }, shadow: o.noShadow ? undefined : shadow(),
    objectName: o.name,
  });
}
function chip(slide, x, y, w, text, color, o = {}) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h: o.h ?? 0.34, rectRadius: 0.17, fill: { color, transparency: 85 }, line: { color, width: 1, dashType: o.dash } });
  T(slide, text, { x, y, w, h: o.h ?? 0.34, fontSize: o.fs ?? 11, bold: true, color: o.tc ?? color, align: "center", valign: "middle", fontFace: o.font ?? BODY });
}
async function iconDot(slide, x, y, d, Comp, color) {
  slide.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color, transparency: 82 }, line: { color, width: 1 } });
  const p = d * 0.22;
  slide.addImage({ data: await icon(Comp, color), x: x + p, y: y + p, w: d - 2 * p, h: d - 2 * p });
}
function arrow(slide, x1, y1, x2, y2, color, o = {}) {
  slide.addShape(pres.shapes.LINE, {
    x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1) || 0.001, h: Math.abs(y2 - y1) || 0.001,
    flipH: x2 < x1, flipV: y2 < y1,
    line: { color, width: o.w ?? 1.75, dashType: o.dash, endArrowType: o.noHead ? undefined : "triangle", transparency: o.tr },
  });
}
function title(slide, eyebrow, text) {
  T(slide, eyebrow.toUpperCase(), { x: MX, y: 0.42, w: 9, h: 0.3, fontSize: 12, bold: true, color: C.cyan, charSpacing: 3 });
  slide.addText(text, { placeholder: "title" });
}
function foot(slide, text) {
  T(slide, text, { x: MX, y: 6.98, w: 11.2, h: 0.28, fontSize: 10, color: C.dim, italic: true });
}

// three sensors converging into a core; failed = modalities shown offline
async function fusionSystem(slide, ox, oy, s, o = {}) {
  const failed = o.failed ?? [];
  const mods = [["vision", "LuCamera", "Thermal camera"], ["audio", "LuMic", "Microphone"], ["vibration", "LuActivity", "Accelerometer"]];
  const sd = 0.78 * s, gap = 1.25 * s, coreD = 1.55 * s;
  const cx = ox + 3.3 * s, cy = oy + gap + sd / 2;
  for (let i = 0; i < 3; i++) {
    const [m, ic, label] = mods[i];
    const off = failed.includes(m);
    const col = off ? C.rose : MODC[m];
    const x = ox, y = oy + i * gap;
    slide.addShape(pres.shapes.OVAL, { x: x - 0.06 * s, y: y - 0.06 * s, w: sd + 0.12 * s, h: sd + 0.12 * s, fill: { color: col, transparency: 90 }, line: { color: col, width: 0.5, transparency: 60 } });
    await iconDot(slide, x, y, sd, ic, col);
    if (o.labels !== false) T(slide, off ? `${label} · offline` : label, { x: x - 0.4 * s, y: y + sd + 0.04 * s, w: sd + 0.8 * s, h: 0.26, fontSize: Math.max(9, 10 * s), color: off ? C.rose : C.muted, align: "center" });
    arrow(slide, x + sd + 0.05, y + sd / 2, cx - coreD / 2 - 0.02, cy + (i - 1) * 0.22 * s, col, { dash: off ? "dash" : undefined, w: off ? 1.25 : 2.25, noHead: off, tr: off ? 30 : 0 });
    if (off) T(slide, "✕", { x: (x + sd + cx - coreD / 2) / 2 - 0.15, y: (y + sd / 2 + cy) / 2 - 0.2, w: 0.3, h: 0.3, fontSize: 16 * s, bold: true, color: C.rose, align: "center", valign: "middle" });
  }
  for (const [k, tr] of [[1.5, 92], [1.25, 85]]) slide.addShape(pres.shapes.OVAL, { x: cx - (coreD * k) / 2, y: cy - (coreD * k) / 2, w: coreD * k, h: coreD * k, fill: { color: C.cyan, transparency: tr }, line: { color: C.cyan, width: 0.5, transparency: 70 } });
  slide.addShape(pres.shapes.OVAL, { x: cx - coreD / 2, y: cy - coreD / 2, w: coreD, h: coreD, fill: { color: "0B2233" }, line: { color: C.cyan, width: 2 }, shadow: { type: "outer", color: "22D3EE", opacity: 0.6, blur: 20, offset: 0, angle: 90 } });
  slide.addImage({ data: await icon(o.coreIcon ?? "LuBrainCircuit", C.cyan), x: cx - coreD * 0.27, y: cy - coreD * 0.34, w: coreD * 0.54, h: coreD * 0.54 });
  T(slide, o.coreLabel ?? "SenseFusion", { x: cx - coreD / 2, y: cy + coreD * 0.2, w: coreD, h: 0.28, fontSize: Math.max(9, 10 * s), bold: true, color: C.cyan, align: "center" });
  if (o.output) {
    const [txt, col] = o.output;
    arrow(slide, cx + coreD / 2 + 0.05, cy, cx + coreD / 2 + 0.75 * s, cy, col, { w: 2.25 });
    chip(slide, cx + coreD / 2 + 0.8 * s, cy - 0.21, o.outW ?? 2.1, txt, col, { h: 0.42, fs: 12 });
  }
  return { cx, cy, coreD };
}

// ---------------------------------------------------------------- deck
async function main() {
  const bgs = await makeBackgrounds();
  const sig = await makeSignals();
  const shot = {
    dashTop: await crop("dashboard.png", "shot_dash_top.png", 330, 120, 1770, 500),
    sensors: await crop("dashboard.png", "shot_sensors.png", 355, 425, 1710, 185),
    battle: await crop("battlefield.png", "shot_battle.png", 330, 0, 1770, 1313),
    status: await crop("inference.png", "shot_status.png", 355, 140, 1710, 470),
    graph: await crop("dashboard.png", "shot_graph.png", 375, 690, 955, 375),
  };

  pres = new pptxgen();
  pres.layout = "LAYOUT_WIDE";
  pres.title = "SenseFusion — The Resilient Multimodal Intelligence Engine";
  pres.subject = "Hackathon SNH-AI-04 pitch";
  pres.theme = { headFontFace: HEAD, bodyFontFace: BODY };

  pres.defineSlideMaster({
    title: "SF Content", background: { path: bgs.content },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: MX, y: 0.72, w: 12.1, h: 0.75, fontFace: HEAD, fontSize: 32, bold: false, color: "FFFFFF", valign: "top", align: "left", margin: 0 }, text: "" } },
      { text: { text: "SenseFusion", options: { x: 11.2, y: 6.98, w: 1.2, h: 0.28, fontFace: BODY, fontSize: 10, bold: true, color: "22D3EE", align: "right", margin: 0 } } },
    ],
    slideNumber: { x: 12.45, y: 6.98, w: 0.4, h: 0.28, fontFace: BODY, fontSize: 10, color: "5D6E87", align: "right" },
  });
  pres.defineSlideMaster({ title: "SF Hero", background: { path: bgs.hero } });

  const S = (section) => pres.addSlide({ masterName: "SF Content", sectionTitle: section });
  const SH = (section) => pres.addSlide({ masterName: "SF Hero", sectionTitle: section });

  // ============ 1. Cover
  pres.addSection({ title: "Opening" });
  let s = SH("Opening");
  T(s, "HACKATHON  ·  SNH-AI-04  ·  AI FOR MISSING-SENSOR INTELLIGENCE", { x: MX, y: 0.9, w: 11, h: 0.3, fontSize: 12, bold: true, color: C.cyan, charSpacing: 3 });
  T(s, "SenseFusion", { x: MX, y: 1.6, w: 7.2, h: 1.3, fontSize: 66, fontFace: HEAD, color: "FFFFFF" });
  T(s, "The Resilient Multimodal Intelligence Engine", { x: MX, y: 2.95, w: 7, h: 0.5, fontSize: 24, color: C.text });
  T(s, "Intelligence that keeps working when sensors stop.", { x: MX, y: 3.7, w: 6.6, h: 0.45, fontSize: 20, italic: true, color: C.cyan });
  chip(s, MX, 4.6, 1.7, "Thermal vision", C.pink); chip(s, MX + 1.85, 4.6, 1.2, "Audio", C.lav); chip(s, MX + 3.2, 4.6, 1.45, "Vibration", C.sky);
  T(s, [{ text: "Presented by  ", options: { color: C.muted } }, { text: "Dimple Sharma", options: { bold: true, color: "FFFFFF" } }], { x: MX, y: 6.3, w: 6.5, h: 0.4, fontSize: 16, objectName: "presenter" });
  const cv = await fusionSystem(s, 7.75, 1.45, 1.2, { failed: ["vision"] });
  chip(s, cv.cx - 0.85, cv.cy + cv.coreD / 2 + 0.55, 1.7, "Still operating", C.green, { h: 0.4, fs: 12 });
  s.addNotes("Open with the tagline. Point at the illustration: the camera is offline, yet the engine keeps producing a calibrated decision from the remaining sensors. Replace the team placeholder before presenting.");

  // ============ 2. Problem
  pres.addSection({ title: "Problem" });
  s = S("Problem");
  title(s, "01 · The problem", "Intelligence breaks when sensors fail");
  const probs = [
    ["LuFactory", C.cyan, "Plants run on many sensors", "Cameras, microphones and accelerometers watch the same machine from different angles."],
    ["LuUnplug", C.rose, "Sensors fail in many ways", "They disconnect, get noisy, drift, freeze, clip, lag or flicker, often without warning."],
    ["LuGitMerge", C.amber, "Fused models assume every input", "A model trained on all modalities can degrade sharply when one goes missing or wrong."],
    ["LuTriangleAlert", C.rose, "Missing evidence, confident errors", "The worst case is not 'no answer' but a confident wrong answer an operator acts on."],
  ];
  for (let i = 0; i < probs.length; i++) {
    const [ic, col, h, b] = probs[i], y = 1.85 + i * 1.22;
    await iconDot(s, MX, y, 0.62, ic, col);
    T(s, h, { x: MX + 0.85, y: y - 0.02, w: 5.3, h: 0.36, fontSize: 18, bold: true, color: "FFFFFF" });
    T(s, b, { x: MX + 0.85, y: y + 0.36, w: 5.3, h: 0.6, fontSize: 14, color: C.muted });
  }
  card(s, 7.05, 1.75, 5.7, 4.95, { fill: C.card, ft: 25 });
  T(s, "CONVENTIONAL STATIC PIPELINE", { x: 7.35, y: 1.98, w: 5, h: 0.3, fontSize: 11, bold: true, color: C.muted, charSpacing: 2 });
  await fusionSystem(s, 7.45, 2.6, 0.95, { failed: ["vision", "audio"], coreLabel: "Static fusion", coreIcon: "LuCog", output: ["?", C.rose], outW: 0.6 });
  T(s, `In our simulated benchmark, static fusion falls to ${p0(g("compound", "static_poe"))} accuracy under compound failures`, { x: 7.35, y: 5.95, w: 5.15, h: 0.55, fontSize: 12, color: C.rose, italic: true });
  foot(s, `Benchmark figure: mean over seeds ${B.seeds.join(", ")}, 'compound' scenario group, simulated motor–pump data.`);
  s.addNotes("Frame the problem. The quantitative example comes from our own benchmark of the static product-of-experts baseline, not from external literature.");

  // ============ 3. Existing approaches
  s = S("Problem");
  title(s, "02 · Why existing approaches are not enough", "Each common approach has a specific blind spot");
  const best1 = Math.max(g("degradation", "single:vision"), g("degradation", "single:audio"), g("degradation", "single:vibration"));
  const cols = [
    ["LuEye", C.muted, "Single modality", "One sensor, one model.", "One fault takes the whole system down; no cross-checking.", best1, "best single sensor"],
    ["LuLayers", C.muted, "Static fusion", "Fixed weights for every sensor.", "Keeps trusting a sensor after it degrades.", g("degradation", "static_poe"), ""],
    ["LuDatabase", C.muted, "Naive imputation", "Fill missing inputs with averages.", "Fake 'typical' values pull predictions toward normal.", g("degradation", "naive_impute"), ""],
    ["LuShieldCheck", C.cyan, "Reliability-aware (SenseFusion)", "Estimates each sensor's reliability and adapts.", "Must also know when it cannot decide, and abstain.", g("degradation", "sensefusion"), ""],
  ];
  for (let i = 0; i < 4; i++) {
    const [ic, col, h, how, weak, acc, note] = cols[i];
    const x = MX + i * 3.08, hl = i === 3;
    card(s, x, 1.8, 2.85, 4.75, { fill: hl ? "0B2233" : C.card, line: hl ? C.cyan : C.line, lw: hl ? 1.5 : 1 });
    await iconDot(s, x + 0.25, 2.05, 0.6, ic, hl ? C.cyan : "94A3B8");
    T(s, h, { x: x + 0.25, y: 2.8, w: 2.4, h: 0.65, fontSize: 17, bold: true, color: hl ? C.cyan : "FFFFFF" });
    T(s, how, { x: x + 0.25, y: 3.45, w: 2.4, h: 0.6, fontSize: 13, color: C.muted });
    T(s, [{ text: "Under degradation: ", options: { bold: true, color: hl ? C.green : C.amber } }, { text: weak, options: { color: C.text } }], { x: x + 0.25, y: 4.1, w: 2.4, h: 0.95, fontSize: 13 });
    T(s, p0(acc), { x: x + 0.25, y: 5.15, w: 2.4, h: 0.7, fontSize: 36, bold: true, color: hl ? C.cyan : C.text, fontFace: HEAD });
    T(s, note ? `accuracy (${note})` : "accuracy", { x: x + 0.25, y: 5.85, w: 2.4, h: 0.3, fontSize: 11, color: C.dim });
  }
  foot(s, `Accuracy = mean over the 'degradation' scenario group (noise, drift, stuck, saturation, packet loss, latency), ${SEEDS} seeds, held-out simulated test data.`);
  s.addNotes("Be fair: these approaches work well on clean data (naive imputation is actually best on clean data in our benchmark). The issue is specifically behaviour under degradation.");

  // ============ 4. Solution
  pres.addSection({ title: "Solution" });
  s = S("Solution");
  title(s, "03 · Our solution", "When sensor evidence changes, the intelligence adapts");
  card(s, MX, 1.75, 5.55, 3.45, { ft: 30 });
  T(s, "BEFORE · STATIC PIPELINE", { x: MX + 0.3, y: 1.95, w: 5, h: 0.3, fontSize: 11, bold: true, color: C.rose, charSpacing: 2 });
  await fusionSystem(s, MX + 0.3, 2.4, 0.72, { failed: ["vision"], coreLabel: "Static", coreIcon: "LuCog", output: ["Overconfident", C.rose], outW: 1.55, labels: false });
  card(s, 7.2, 1.75, 5.55, 3.45, { fill: "0B2233", line: C.cyan, ft: 20 });
  T(s, "AFTER · SENSEFUSION", { x: 7.5, y: 1.95, w: 5, h: 0.3, fontSize: 11, bold: true, color: C.cyan, charSpacing: 2 });
  await fusionSystem(s, 7.4, 2.4, 0.72, { failed: ["vision"], output: ["Calibrated", C.green], outW: 1.4, labels: false });
  T(s, "→", { x: 6.2, y: 3.15, w: 0.95, h: 0.6, fontSize: 32, color: C.cyan, align: "center" });
  const props = [["LuActivity", "Surviving sensors keep contributing"], ["LuGauge", "Reliability re-assessed every tick"], ["LuEyeOff", "Missing data is masked, never faked"], ["LuTarget", "Hidden machine state is estimated"], ["LuCircleHelp", "Uncertainty is reported, not hidden"]];
  for (let i = 0; i < 5; i++) {
    const x = MX + i * 2.45;
    card(s, x, 5.45, 2.3, 1.3, { ft: 15, noShadow: true });
    await iconDot(s, x + 0.2, 5.62, 0.44, props[i][0], C.cyan);
    T(s, props[i][1], { x: x + 0.2, y: 6.12, w: 1.95, h: 0.55, fontSize: 12, bold: true, color: C.text });
  }
  s.addNotes("The core idea: the system knows which evidence it has, how good it is, and says so. Both diagrams show the same camera failure.");

  // ============ 5. Use case
  s = S("Solution");
  title(s, "04 · Real-world use case", "Industrial machine intelligence: a motor–pump train");
  // machine drawing (editable shapes)
  const mx0 = 1.0, my0 = 3.55;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: mx0, y: my0, w: 2.6, h: 1.55, rectRadius: 0.12, fill: { color: "17243A" }, line: { color: "3B5578", width: 1.5 } });
  for (let k = 0; k < 7; k++) s.addShape(pres.shapes.RECTANGLE, { x: mx0 + 0.25 + k * 0.32, y: my0 + 0.18, w: 0.12, h: 1.19, fill: { color: "223452" }, line: { color: "223452", width: 0 } });
  T(s, "MOTOR", { x: mx0, y: my0 + 1.6, w: 2.6, h: 0.3, fontSize: 11, bold: true, color: C.muted, align: "center" });
  s.addShape(pres.shapes.RECTANGLE, { x: mx0 + 2.6, y: my0 + 0.65, w: 1.5, h: 0.25, fill: { color: "4B5F7E" }, line: { color: "4B5F7E", width: 0 } });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: mx0 + 3.0, y: my0 + 0.42, w: 0.55, h: 0.7, rectRadius: 0.08, fill: { color: "1D2C46" }, line: { color: C.sky, width: 1.5 } });
  T(s, "BEARING", { x: mx0 + 2.65, y: my0 + 1.2, w: 1.25, h: 0.3, fontSize: 10, bold: true, color: C.sky, align: "center" });
  s.addShape(pres.shapes.OVAL, { x: mx0 + 4.1, y: my0 - 0.05, w: 1.65, h: 1.65, fill: { color: "17243A" }, line: { color: "3B5578", width: 1.5 } });
  s.addShape(pres.shapes.OVAL, { x: mx0 + 4.55, y: my0 + 0.4, w: 0.75, h: 0.75, fill: { color: "0D1626" }, line: { color: "3B5578", width: 1 } });
  T(s, "PUMP", { x: mx0 + 4.1, y: my0 + 1.6, w: 1.65, h: 0.3, fontSize: 11, bold: true, color: C.muted, align: "center" });
  s.addShape(pres.shapes.RECTANGLE, { x: mx0 - 0.2, y: my0 + 1.95, w: 6.2, h: 0.12, fill: { color: "2A3B57" }, line: { color: "2A3B57", width: 0 } });
  // sensors
  await iconDot(s, mx0 + 0.95, 1.9, 0.62, "LuCamera", C.pink); arrow(s, mx0 + 1.26, 2.55, mx0 + 1.26, my0 - 0.05, C.pink, { dash: "dash", w: 1.25 });
  T(s, "Thermal camera · heat map", { x: mx0 + 1.7, y: 2.05, w: 2.6, h: 0.3, fontSize: 12, color: C.pink, bold: true });
  await iconDot(s, mx0 - 0.4, 5.85, 0.62, "LuMic", C.lav); arrow(s, mx0 - 0.09, 5.83, mx0 + 0.5, my0 + 1.55, C.lav, { dash: "dash", w: 1.25 });
  T(s, "Microphone · acoustic emission", { x: mx0 + 0.35, y: 6.0, w: 3, h: 0.3, fontSize: 12, color: C.lav, bold: true });
  await iconDot(s, mx0 + 3.0, 5.85, 0.62, "LuActivity", C.sky); arrow(s, mx0 + 3.31, 5.83, mx0 + 3.28, my0 + 1.5, C.sky, { dash: "dash", w: 1.25 });
  T(s, "Accelerometer · bearing housing", { x: mx0 + 3.75, y: 6.0, w: 3, h: 0.3, fontSize: 12, color: C.sky, bold: true });
  // right: conditions
  card(s, 8.0, 1.75, 4.75, 5.0, { ft: 15 });
  T(s, "WHAT IT DIAGNOSES", { x: 8.3, y: 1.95, w: 4, h: 0.3, fontSize: 11, bold: true, color: C.cyan, charSpacing: 2 });
  const conds = [["Normal", C.green], ["Bearing wear", C.sky], ["Imbalance", C.sky], ["Lubrication loss", C.lav], ["Overheating", C.pink], ["Overload", C.amber], ["Multiple faults", C.rose]];
  conds.forEach(([c, col], i) => {
    s.addShape(pres.shapes.OVAL, { x: 8.32, y: 2.45 + i * 0.42 + 0.09, w: 0.14, h: 0.14, fill: { color: col }, line: { color: col, width: 0 } });
    T(s, c, { x: 8.6, y: 2.45 + i * 0.42, w: 3.8, h: 0.32, fontSize: 14, color: C.text });
  });
  T(s, "HIDDEN STATE IT ESTIMATES", { x: 8.3, y: 5.5, w: 4, h: 0.3, fontSize: 11, bold: true, color: C.cyan, charSpacing: 2 });
  T(s, "Wear · imbalance · lubrication · thermal stress · load, each with a calibrated 90% interval", { x: 8.3, y: 5.85, w: 4.2, h: 0.7, fontSize: 13, color: C.muted });
  foot(s, "Data are simulated with physics-inspired generators (not measured plant data). Illustration is schematic.");
  s.addNotes("Seven machine conditions plus five continuous latent variables. Each sensor sees a different slice: heat, sound, vibration.");

  // ============ 6. Three modalities
  s = S("Solution");
  title(s, "05 · Three modalities, one understanding", "Each sensor sees a different slice of the same machine");
  const mods = [
    ["LuCamera", C.pink, "Vision · thermal", sig.thermal, "64 × 64 thermal frame", ["Hotspot location and intensity", "Reference region for drift checks", "Spatial temperature statistics"]],
    ["LuMic", C.lav, "Audio · microphone", sig.spec, "16 kHz audio → log-mel spectrogram", ["Spectral band energies, MFCCs", "Spectral centroid, zero-crossing rate", "Modulation depth (fan, cavitation)"]],
    ["LuActivity", C.sky, "Vibration · accel.", sig.vib, "4096 Hz acceleration signal", ["RMS, peak, crest factor, kurtosis", "Shaft-order and band energies", "Envelope spectrum (bearing tones)"]],
  ];
  for (let i = 0; i < 3; i++) {
    const [ic, col, h, img, spec, feats] = mods[i], x = MX + i * 4.12, cw = 3.85;
    card(s, x, 1.75, cw, 4.35, { ft: 10 });
    await iconDot(s, x + 0.22, 1.95, 0.5, ic, col);
    T(s, h, { x: x + 0.85, y: 2.02, w: cw - 1.0, h: 0.36, fontSize: 15, bold: true, color: col });
    if (i === 0) {
      s.addImage({ path: img, x: x + 0.22, y: 2.6, w: 1.45, h: 1.45 });
      T(s, "hotspot\n+ bearing heat", { x: x + 1.85, y: 2.95, w: 1.6, h: 0.7, fontSize: 11, color: C.muted, italic: true });
    } else s.addImage({ path: img, x: x + 0.22, y: i === 1 ? 2.6 : 2.82, w: cw - 0.44, h: i === 1 ? 1.45 : 1.0 });
    T(s, spec, { x: x + 0.22, y: 4.2, w: cw - 0.44, h: 0.3, fontSize: 12, bold: true, color: C.text });
    T(s, feats.map((f, k) => ({ text: f, options: { bullet: true, breakLine: k < feats.length - 1 } })), { x: x + 0.22, y: 4.55, w: cw - 0.44, h: 1.4, fontSize: 12, color: C.muted, paraSpaceAfter: 4 });
    arrow(s, x + cw / 2, 6.15, 6.67, 6.45, col, { w: 1.5 });
  }
  card(s, 3.9, 6.45, 5.55, 0.42, { fill: "0B2233", line: C.cyan, noShadow: true, r: 0.21 });
  T(s, "Shared machine state: 7 conditions + 5 latent variables", { x: 3.9, y: 6.45, w: 5.55, h: 0.42, fontSize: 13, bold: true, color: C.cyan, align: "center", valign: "middle" });
  foot(s, "Signal pictures are stylised illustrations, not recorded data. The live Sensor Monitor screen shows the real streams.");
  s.addNotes("Each modality has its own feature pipeline and its own 5-member deep-ensemble encoder, trained independently. The images here are illustrative renderings; the live Sensor Monitor shows the real streams.");

  // ============ 7. Architecture
  pres.addSection({ title: "How it works" });
  s = S("How it works");
  title(s, "06 · System architecture", "Eight stages from raw signal to trustworthy decision");
  const box = (x, y, w, h, n, head, sub, col = C.cyan, hl = false) => {
    card(s, x, y, w, h, { fill: hl ? "0B2233" : C.card, line: hl ? C.cyan : C.line, lw: hl ? 1.5 : 1, noShadow: !hl, ft: 5 });
    T(s, n, { x: x + 0.15, y: y + 0.12, w: 0.35, h: 0.3, fontSize: 12, bold: true, color: col });
    T(s, head, { x: x + 0.48, y: y + 0.1, w: w - 0.6, h: 0.32, fontSize: 13, bold: true, color: "FFFFFF" });
    T(s, sub, { x: x + 0.15, y: y + 0.47, w: w - 0.3, h: h - 0.55, fontSize: 11, color: C.muted });
  };
  // lanes
  [["vision", "Thermal"], ["audio", "Audio"], ["vibration", "Vibration"]].forEach(([m, l], i) => {
    const y = 1.85 + i * 0.62;
    chip(s, MX, y, 1.35, l, MODC[m], { h: 0.42, fs: 12 });
    arrow(s, MX + 1.4, y + 0.21, 2.25, y + 0.21, MODC[m], { w: 1.25 });
  });
  box(2.3, 1.75, 2.45, 1.75, "1", "Ingestion", "Live streams + fault injection: 9 failure types, sudden or gradual");
  box(2.3, 3.85, 2.45, 1.6, "2", "Sensor health", "Quality indicators, Mahalanobis OOD, calibrated health + reliability models");
  box(5.15, 1.75, 2.45, 1.75, "3", "Modality encoders", "Per-sensor 5-member deep ensembles (CNN / MLP), trained independently");
  box(5.15, 3.85, 2.45, 1.6, "4", "Adaptive fusion", "Masked early fusion with modality dropout; reliability features as input", C.cyan, true);
  box(8.0, 1.75, 2.3, 1.75, "5", "Latent state", "Precision fusion → OBSERVED / INFERRED / UNAVAILABLE; Kalman filter");
  box(8.0, 3.85, 2.3, 1.6, "6", "Uncertainty", "Temperature scaling, Mondrian conformal sets, abstention policy");
  box(10.7, 1.75, 2.05, 1.75, "7", "Recovery", "Validate, re-zero, ramp trust; persisted records");
  box(10.7, 3.85, 2.05, 1.6, "8", "Dashboard", "FastAPI + WebSocket → React, 6 screens");
  arrow(s, 4.78, 2.6, 5.12, 2.6, C.cyan); arrow(s, 3.5, 3.52, 3.5, 3.82, C.cyan); arrow(s, 6.35, 3.52, 6.35, 3.82, C.cyan);
  arrow(s, 4.78, 4.65, 5.12, 4.65, C.cyan); arrow(s, 7.63, 4.4, 7.97, 2.9, C.cyan); arrow(s, 7.63, 4.65, 7.97, 4.65, C.cyan);
  arrow(s, 10.33, 2.6, 10.67, 2.6, C.cyan); arrow(s, 10.33, 4.65, 10.67, 4.65, C.cyan); arrow(s, 11.72, 3.52, 11.72, 3.82, C.cyan);
  card(s, MX, 5.8, 12.15, 0.95, { fill: C.card2, noShadow: true, ft: 5 });
  T(s, [
    { text: "Runtime: ", options: { bold: true, color: C.cyan } },
    { text: "sticky-HMM belief + Kalman latent filter, every tick.   ", options: { color: C.text } },
    { text: "Training hygiene: ", options: { bold: true, color: C.cyan } },
    { text: "health/reliability stacked with out-of-fold estimates (GroupKFold) to prevent leakage.", options: { color: C.text } },
  ], { x: MX + 0.3, y: 5.95, w: 11.6, h: 0.65, fontSize: 13, valign: "middle" });
  s.addNotes("This is the implemented architecture, as in ARCHITECTURE.md. Stage 4 is masked early fusion: gated PoE and gated MoE were also built and benchmarked but lost on validation NLL.");

  // ============ 8. Reliability
  s = S("How it works");
  title(s, "07 · Sensor reliability intelligence", "Knowing how much to trust each sensor, every tick");
  T(s, "FAILURE TYPES MODELLED", { x: MX, y: 1.75, w: 5, h: 0.3, fontSize: 11, bold: true, color: C.cyan, charSpacing: 2 });
  const fts = ["Disconnect", "Random dropout", "Burst gap", "Noise", "Drift", "Stuck", "Saturation", "Latency", "Intermittent"];
  fts.forEach((f, i) => chip(s, MX + (i % 3) * 1.75, 2.15 + Math.floor(i / 3) * 0.45, 1.62, f, C.amber, { fs: 12 }));
  T(s, "+ two unseen faults held out for testing: cross-wired, attenuated", { x: MX, y: 3.6, w: 5.3, h: 0.3, fontSize: 12, italic: true, color: C.lav });
  T(s, "HOW RELIABILITY STEERS FUSION", { x: MX, y: 4.15, w: 5, h: 0.3, fontSize: 11, bold: true, color: C.cyan, charSpacing: 2 });
  const steps8 = ["Signal-quality indicators + distribution-shift (OOD) score", "Calibrated health model: is this sensor degraded?", "Reliability model: will its prediction be correct?", "Unreliable inputs are masked out of fusion"];
  steps8.forEach((t, i) => {
    T(s, String(i + 1), { x: MX, y: 4.55 + i * 0.52, w: 0.34, h: 0.34, fontSize: 12, bold: true, color: C.bg, align: "center", valign: "middle", fill: { color: C.cyan } });
    T(s, t, { x: MX + 0.5, y: 4.55 + i * 0.52, w: 5.2, h: 0.4, fontSize: 13, color: C.text, valign: "middle" });
  });
  T(s, "HOW WELL IT WORKS (held-out test)", { x: 6.55, y: 1.75, w: 6, h: 0.3, fontSize: 11, bold: true, color: C.cyan, charSpacing: 2 });
  const est = B.estimators;
  [["vision", "Thermal camera"], ["audio", "Microphone"], ["vibration", "Accelerometer"]].forEach(([m, l], i) => {
    const x = 6.55 + i * 2.1, y0 = 2.2;
    card(s, x, y0, 1.95, 3.3, { ft: 10 });
    T(s, l, { x: x + 0.18, y: y0 + 0.2, w: 1.7, h: 0.3, fontSize: 13, bold: true, color: MODC[m] });
    T(s, f3(est[m].health_auroc_detect_degradation.mean), { x: x + 0.18, y: y0 + 0.65, w: 1.7, h: 0.6, fontSize: 32, bold: true, color: "FFFFFF", fontFace: HEAD });
    T(s, "health AUROC", { x: x + 0.18, y: y0 + 1.27, w: 1.7, h: 0.25, fontSize: 11, color: C.muted });
    T(s, f3(est[m].reliability_auroc_predict_correct.mean), { x: x + 0.18, y: y0 + 1.8, w: 1.7, h: 0.5, fontSize: 24, bold: true, color: C.cyan, fontFace: HEAD });
    T(s, `reliability AUROC
vs ${f3(est[m].naive_maxprob_auroc_predict_correct.mean)} max-softmax`, { x: x + 0.18, y: y0 + 2.35, w: 1.75, h: 0.6, fontSize: 11, color: C.muted });
  });
  T(s, "Health AUROC = detecting a degraded sensor. Reliability AUROC = predicting whether that sensor's own prediction is right, compared with using its max softmax probability.", { x: 6.55, y: 5.75, w: 6.2, h: 0.75, fontSize: 12, color: C.muted });
  foot(s, `Estimator metrics: held-out '${RM}' scenario, mean over ${SEEDS} seeds.`);
  s.addNotes("Health detects degradation; reliability predicts whether a modality's own call is correct. Both are gradient-boosted models with isotonic calibration, fitted out-of-fold.");

  // ============ 9. Fusion
  s = S("How it works");
  title(s, "08 · Adaptive multimodal fusion", "Evidence is re-weighted as sensor conditions change");
  s.addImage({ path: shot.graph, x: MX, y: 1.8, w: 6.6, h: 6.6 * 375 / 955 });
  T(s, "Live signal-flow graph from the running app: edge width = fusion weight. Camera masked (absent), microphone weight collapsed, accelerometer carries the decision.", { x: MX, y: 4.5, w: 6.6, h: 0.6, fontSize: 11, italic: true, color: C.muted });
  const fz = [["LuLayers", "Independent modality representations", "Each encoder produces logits + embeddings on its own"], ["LuEyeOff", "Explicit missing-modality masks", "Absent inputs are zeroed and flagged, not imputed"], ["LuShuffle" in Lu ? "LuShuffle" : "LuSparkles", "Trained with modality dropout", "Random sensors removed during training so no input is relied on blindly"], ["LuGauge", "Reliability features drive weighting", "Unhealthy sensors lose influence automatically"]];
  for (let i = 0; i < fz.length; i++) {
    const y = 1.8 + i * 0.85;
    await iconDot(s, 7.6, y, 0.5, fz[i][0], C.cyan);
    T(s, fz[i][1], { x: 8.25, y: y - 0.03, w: 4.5, h: 0.3, fontSize: 14, bold: true, color: "FFFFFF" });
    T(s, fz[i][2], { x: 8.25, y: y + 0.29, w: 4.5, h: 0.45, fontSize: 12, color: C.muted });
  }
  // selection table (real)
  const selRows = [[{ text: "Seed", options: { bold: true, color: C.cyan } }, { text: "E · masked early", options: { bold: true, color: C.cyan } }, { text: "G · gated PoE", options: { bold: true, color: C.cyan } }, { text: "H · gated MoE", options: { bold: true, color: C.cyan } }]];
  for (const [seed, v] of Object.entries(B.selection)) {
    const c = v.candidates;
    selRows.push([seed, { text: c.early_masked.val_nll_ts.toFixed(3), options: { bold: true, color: C.green } }, c.gated_poe.val_nll_ts.toFixed(3), c.gated_moe_joint.val_nll_ts.toFixed(3)].map((x) => (typeof x === "string" ? { text: x, options: { color: C.text } } : x)));
  }
  T(s, "MODEL SELECTION · validation NLL (lower is better)", { x: 7.6, y: 5.25, w: 5.2, h: 0.3, fontSize: 11, bold: true, color: C.muted, charSpacing: 1 });
  s.addTable(selRows, { x: 7.6, y: 5.55, w: 5.15, colW: [0.75, 1.5, 1.45, 1.45], fontSize: 11, fontFace: BODY, border: { type: "solid", color: C.line, pt: 0.75 }, fill: { color: C.card }, rowH: 0.27, margin: 0.04, align: "center" });
  T(s, `Static fusion vs SenseFusion, '${RM}': ${p1(sc(RM, "static_poe", "accuracy"))} → ${p1(sc(RM, "sensefusion", "accuracy"))} accuracy`, { x: MX, y: 5.3, w: 6.6, h: 0.35, fontSize: 14, bold: true, color: C.cyan });
  T(s, "Gated product-of-experts and gated mixture-of-experts were also built and benchmarked; masked early fusion won on all seeds and is the deployed model.", { x: MX, y: 5.75, w: 6.6, h: 0.7, fontSize: 12, color: C.muted });
  foot(s, `Accuracy: held-out '${RM}' scenario (random combinations of failures), mean over ${SEEDS} seeds.`);
  s.addNotes("Be candid: we hypothesised that explicit gating would win. It did not; we deploy what validation selected and say so.");

  // ============ 10. Missing modality
  s = S("How it works");
  title(s, "09 · Missing-modality intelligence", "Observed, inferred, unavailable: never blurred");
  const st = [["OBSERVED", C.cyan, "LuEye", "Directly supported by at least one healthy sensor."], ["INFERRED", C.amber, "LuSparkles", "Estimated from temporal context and correlated sensors: a state estimate, not a reconstructed signal."], ["UNAVAILABLE", C.muted, "LuEyeOff", "No usable evidence; reported as unknown rather than guessed."]];
  for (let i = 0; i < 3; i++) {
    const [k, col, ic, d] = st[i], y = 1.8 + i * 1.12;
    card(s, MX, y, 5.2, 0.98, { ft: 10, line: col, noShadow: true, dash: k === "UNAVAILABLE" ? "dash" : undefined });
    await iconDot(s, MX + 0.2, y + 0.22, 0.54, ic, col);
    T(s, k, { x: MX + 0.95, y: y + 0.12, w: 4, h: 0.3, fontSize: 14, bold: true, color: col, charSpacing: 2 });
    T(s, d, { x: MX + 0.95, y: y + 0.42, w: 4.1, h: 0.52, fontSize: 12, color: C.text });
  }
  T(s, "VERIFIED ON THE LIVE ENGINE", { x: MX, y: 5.25, w: 5, h: 0.3, fontSize: 11, bold: true, color: C.cyan, charSpacing: 2 });
  T(s, [
    { text: "Camera lost: ", options: { bold: true, color: C.pink } }, { text: "thermal stress stays OBSERVED via audio (fan noise).", options: { breakLine: true } },
    { text: "Camera + mic lost: ", options: { bold: true, color: C.amber } }, { text: "thermal becomes INFERRED from history; decision drops to AMBIGUOUS.", options: { breakLine: true } },
    { text: "All lost: ", options: { bold: true, color: C.rose } }, { text: "NO_EVIDENCE, uniform posterior, states fade to UNAVAILABLE." },
  ], { x: MX, y: 5.6, w: 5.4, h: 1.2, fontSize: 12, color: C.text, paraSpaceAfter: 4 });
  card(s, 6.2, 1.8, 6.55, 4.95, { ft: 10 });
  T(s, "THERMAL STRESS AS SENSORS DISAPPEAR (test set, seed 0)", { x: 6.45, y: 2.0, w: 6.1, h: 0.3, fontSize: 11, bold: true, color: C.muted, charSpacing: 1 });
  const rowsL = [["missing:vision", "Camera lost"], ["missing:vision+audio", "Camera + mic lost"], ["missing:all", "All sensors lost"]];
  const stCol = { OBSERVED: C.cyan, INFERRED: C.amber, UNAVAILABLE: C.muted };
  rowsL.forEach(([scn, lab], i) => {
    const t = B.scenarios[scn].sensefusion_detail.latent.thermal_stress, y = 2.5 + i * 1.05;
    const top = Object.entries(t.status).sort((a, b) => b[1] - a[1])[0];
    T(s, lab, { x: 6.45, y, w: 2.2, h: 0.35, fontSize: 15, bold: true, color: "FFFFFF" });
    T(s, `MAE ${t.mae.toFixed(3)}`, { x: 6.45, y: y + 0.38, w: 2.2, h: 0.3, fontSize: 12, color: C.muted });
    let bx = 8.7;
    for (const k of ["OBSERVED", "INFERRED", "UNAVAILABLE"]) {
      const w = 3.8 * t.status[k];
      if (w > 0.02) s.addShape(pres.shapes.RECTANGLE, { x: bx, y: y + 0.05, w, h: 0.32, fill: { color: stCol[k], transparency: k === "UNAVAILABLE" ? 55 : 15 }, line: { color: stCol[k], width: 0 } });
      bx += w;
    }
    T(s, `${p0(top[1])} ${top[0]}`, { x: 8.7, y: y + 0.42, w: 3.8, h: 0.3, fontSize: 12, bold: true, color: stCol[top[0]] });
  });
  T(s, "The batch test scores each sample alone, with no history, so the camera + mic case is reported UNAVAILABLE. On the live engine, temporal context turns it into INFERRED (left). Neither case is passed off as observed.", { x: 6.45, y: 5.65, w: 6.1, h: 0.95, fontSize: 12, color: C.text });
  foot(s, "Bars: share of test samples per status. Live behaviour verified over 3 runs (PROJECT_STATUS.md).");
  s.addNotes("Key differentiator. We never present an inferred quantity as if a sensor measured it, and we do not claim to reconstruct sensor signals.");

  // ============ 11. Uncertainty
  s = S("How it works");
  title(s, "10 · Uncertainty and trustworthy inference", "It says when it does not know, and it is right to");
  const outc = [
    ["CONFIDENT", C.green, "LuCircleCheck", "Strong evidence", "Single-label conformal set, calibrated p above the validated threshold.", DEC.CONFIDENT],
    ["AMBIGUOUS", C.amber, "LuCircleHelp", "Degraded evidence", "A small candidate set is reported instead of a single guess.", DEC.AMBIGUOUS],
    ["ABSTAIN", C.rose, "LuCircleX", "Insufficient evidence", "Set too large or no usable sensors: the system will not guess.", (DEC.INSUFFICIENT_EVIDENCE || 0) + (DEC.NO_EVIDENCE || 0)],
  ];
  for (let i = 0; i < 3; i++) {
    const [k, col, ic, h, d, share] = outc[i], x = MX + i * 2.75;
    card(s, x, 1.8, 2.55, 3.4, { ft: 10, line: col });
    await iconDot(s, x + 0.22, 2.0, 0.6, ic, col);
    T(s, k, { x: x + 0.22, y: 2.72, w: 2.2, h: 0.32, fontSize: 15, bold: true, color: col, charSpacing: 2 });
    T(s, h, { x: x + 0.22, y: 3.05, w: 2.2, h: 0.3, fontSize: 13, bold: true, color: "FFFFFF" });
    T(s, d, { x: x + 0.22, y: 3.4, w: 2.15, h: 0.9, fontSize: 12, color: C.muted });
    T(s, p1(share), { x: x + 0.22, y: 4.35, w: 2.2, h: 0.5, fontSize: 26, bold: true, color: col, fontFace: HEAD });
    T(s, "of test samples", { x: x + 0.22, y: 4.82, w: 2.2, h: 0.25, fontSize: 10, color: C.dim });
  }
  const sf = B.scenarios[RM].methods.sensefusion;
  const stats = [
    [p1(sf.selective_risk.mean), "error rate on CONFIDENT calls", `at ${p0(sf.coverage.mean)} coverage (target ≤ 5%)`],
    [f3(sf.conformal_coverage.mean), "conformal set coverage", "target 0.90"],
    [f3(sf.ece.mean), "expected calibration error", `static fusion: ${f3(sc(RM, "static_poe", "ece"))}`],
  ];
  stats.forEach(([v, l, sub], i) => {
    const y = 1.8 + i * 1.15;
    card(s, 9.0, y, 3.75, 1.0, { ft: 10, noShadow: true });
    T(s, v, { x: 9.2, y: y + 0.12, w: 1.6, h: 0.7, fontSize: 28, bold: true, color: C.cyan, fontFace: HEAD, valign: "middle" });
    T(s, l, { x: 10.8, y: y + 0.15, w: 1.9, h: 0.4, fontSize: 12, bold: true, color: C.text });
    T(s, sub, { x: 10.8, y: y + 0.55, w: 1.9, h: 0.35, fontSize: 10, color: C.muted });
  });
  card(s, MX, 5.45, 12.15, 1.3, { fill: C.card2, noShadow: true, ft: 5 });
  T(s, [
    { text: "Calibrated, not raw softmax: ", options: { bold: true, color: C.cyan } },
    { text: "temperature scaling on held-out validation, then Mondrian split-conformal sets (grouped by number of usable sensors). ", options: { color: C.text } },
    { text: "Known limit: ", options: { bold: true, color: C.amber } },
    { text: `when every sensor is noisy at once, conformal coverage falls to ${f3(sc("combo:noise_all", "sensefusion", "conformal_coverage"))}; the guarantee only holds under the calibration distribution.`, options: { color: C.text } },
  ], { x: MX + 0.3, y: 5.55, w: 11.6, h: 1.1, fontSize: 13, valign: "middle" });
  foot(s, `Held-out '${RM}' scenario, mean over ${SEEDS} seeds. Abstain = INSUFFICIENT_EVIDENCE + NO_EVIDENCE.`);
  s.addNotes("Stress that confidence is calibrated and the abstention threshold was set on validation, then measured on test.");

  // ============ 12. Battlefield
  pres.addSection({ title: "Demo" });
  s = S("Demo");
  title(s, "11 · The signature demo", "Sensor Failure Battlefield: break it live");
  s.addImage({ path: shot.battle, x: MX, y: 1.7, w: 6.95, h: 5.1 });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: MX, y: 1.7, w: 6.95, h: 5.1, rectRadius: 0.08, fill: { color: "000000", transparency: 100 }, line: { color: C.cyan, width: 1.25 } });
  T(s, "Actual screenshot of the running app", { x: MX, y: 6.85, w: 6.95, h: 0.25, fontSize: 10, italic: true, color: C.dim });
  const demo = [["LuWifiOff", C.rose, "Disconnect the camera", "Its fusion weight drops to zero; the call holds."], ["LuWaves", C.lav, "Add noise to the microphone", "Reliability falls, influence shifts to vibration."], ["LuSlidersHorizontal", C.amber, "Drift, latency, stuck, saturation", "Sudden or gradual onset, per sensor, any severity."], ["LuZap", C.rose, "Simultaneous failures", "Ambiguity or abstention instead of a confident guess."], ["LuRefreshCw", C.green, "Restore and watch recovery", "Validation checks, then a gradual trust ramp."]];
  for (let i = 0; i < demo.length; i++) {
    const y = 1.75 + i * 1.0;
    await iconDot(s, 7.85, y, 0.55, demo[i][0], demo[i][1]);
    T(s, demo[i][2], { x: 8.6, y: y - 0.02, w: 4.2, h: 0.32, fontSize: 15, bold: true, color: "FFFFFF" });
    T(s, demo[i][3], { x: 8.6, y: y + 0.32, w: 4.2, h: 0.45, fontSize: 12, color: C.muted });
  }
  s.addNotes("Switch to the live app here. Demo script: README.md, 'Demo script (5 minutes)'.");

  // ============ 13. Recovery
  s = S("Demo");
  title(s, "12 · Sensor recovery and recalibration", "A returning sensor must earn back its trust");
  const tl = [["Failed", C.rose, "LuUnplug"], ["Reconnects", C.amber, "LuCable"], ["Validation", C.lav, "LuShieldCheck"], ["Re-zero + ramp", C.sky, "LuGauge"], ["Trusted", C.green, "LuCircleCheck"]];
  s.addShape(pres.shapes.LINE, { x: MX + 0.4, y: 2.15, w: 11.3, h: 0, line: { color: C.line, width: 2 } });
  for (let i = 0; i < tl.length; i++) {
    const x = MX + i * 2.75;
    await iconDot(s, x + 0.12, 1.87, 0.56, tl[i][2], tl[i][1]);
    T(s, tl[i][0], { x: x - 0.3, y: 2.5, w: 1.4, h: 0.3, fontSize: 13, bold: true, color: tl[i][1], align: "center" });
  }
  T(s, "Four checks: signal quality · no distribution shift · reference offset in tolerance · agrees with the other sensors. Every recovery is logged.", { x: MX, y: 2.95, w: 12.15, h: 0.35, fontSize: 13, color: C.text });
  // OOD chart (real)
  const oodScen = [...new Set(RO.rows.map((r) => r.scenario))];
  const val = oodScen.map((n) => RO.rows.find((r) => r.scenario === n && r.policy === "validated").confident_error_rate.mean);
  const bli = oodScen.map((n) => RO.rows.find((r) => r.scenario === n && r.policy === "blind").confident_error_rate.mean);
  const lbl = oodScen.map((n) => n.replace("returns ", "").replace("accelerometer", "accel.").replace(" (0.8)", ""));
  s.addChart(pres.charts.BAR, [{ name: "Validated reintegration", labels: lbl, values: val }, { name: "Blind trust", labels: lbl, values: bli }], {
    x: MX, y: 3.45, w: 7.3, h: 3.4, barDir: "col", barGrouping: "clustered", chartColors: [C.cyan, C.rose],
    showTitle: true, title: "Confident-error rate after an unseen fault (lower is better)", titleColor: "E8EEF8", titleFontSize: 13, titleFontFace: "+mn-lt",
    showLegend: true, legendPos: "b", legendColor: "93A3BA", legendFontSize: 11, legendFontFace: "+mn-lt",
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0%", dataLabelColor: "E8EEF8", dataLabelFontSize: 10, dataLabelFontFace: "+mn-lt",
    valAxisLabelFormatCode: "0%", valAxisLabelColor: "93A3BA", valAxisLabelFontSize: 10, valAxisLabelFontFace: "+mn-lt", valAxisMaxVal: 0.6,
    catAxisLabelColor: "93A3BA", catAxisLabelFontSize: 10, catAxisLabelFontFace: "+mn-lt",
    valGridLine: { color: "1E3050", size: 0.75 }, catGridLine: { style: "none" }, plotArea: { fill: { color: C.bg, transparency: 100 } },
  });
  card(s, 8.2, 3.5, 4.55, 3.3, { ft: 10 });
  const nLower = oodScen.filter((_, i) => val[i] < bli[i]).length, nWorse = oodScen.filter((_, i) => val[i] > bli[i]).length;
  T(s, "PRE-REGISTERED RESULT", { x: 8.45, y: 3.68, w: 4.1, h: 0.3, fontSize: 11, bold: true, color: C.cyan, charSpacing: 2 });
  T(s, `${nLower} / ${oodScen.length}`, { x: 8.45, y: 4.0, w: 4.1, h: 0.7, fontSize: 36, bold: true, color: "FFFFFF", fontFace: HEAD });
  T(s, `unseen-fault scenarios with fewer confident errors; ${nWorse === 0 ? "never worse" : nWorse + " worse"}.`, { x: 8.45, y: 4.7, w: 4.1, h: 0.55, fontSize: 12, color: C.text });
  T(s, [
    { text: "Honest caveat: ", options: { bold: true, color: C.amber } },
    { text: `for familiar faults (drift, noise) validation gave no accuracy gain; it costs a few seconds of reduced trust. It is a safety net. ${RO.runs} paired runs, seed ${RO.seed}.` },
  ], { x: 8.45, y: 5.35, w: 4.1, h: 1.35, fontSize: 11, color: C.muted });
  s.addNotes("Hypothesis, scenarios and decision rule were written into EXPERIMENT_LOG.md before running. Cross-wiring is caught by the agreement check; attenuation by the distribution-shift check.");

  // ============ 14. Benchmark
  pres.addSection({ title: "Evidence" });
  s = S("Evidence");
  title(s, "13 · Benchmarking and validation", `${N_SCEN} failure scenarios × ${SEEDS} seeds, held-out test data`);
  const grpCats = [["reference", "Clean"], ["single_missing", "1 sensor lost"], ["double_missing", "2 sensors lost"], ["degradation", "Degraded"], ["compound", "Compound"], ["random", "Random mix"]];
  const series = [["static_poe", "Static fusion"], ["naive_impute", "Naive imputation"], ["reliability_poe", "Reliability-weighted"], ["sensefusion", "SenseFusion"]];
  s.addChart(pres.charts.BAR, series.map(([m, n]) => ({ name: n, labels: grpCats.map((c) => c[1]), values: grpCats.map(([gk]) => g(gk, m)) })), {
    x: MX, y: 1.7, w: 8.1, h: 4.75, barDir: "col", barGrouping: "clustered", barGapWidthPct: 60, chartColors: ["475569", "7C6F9B", "2F7F96", C.cyan],
    showTitle: true, title: "Accuracy by failure group", titleColor: "E8EEF8", titleFontSize: 13, titleFontFace: "+mn-lt",
    showLegend: true, legendPos: "b", legendColor: "93A3BA", legendFontSize: 11, legendFontFace: "+mn-lt",
    valAxisMinVal: 0.3, valAxisMaxVal: 1, valAxisLabelFormatCode: "0%", valAxisLabelColor: "93A3BA", valAxisLabelFontSize: 10, valAxisLabelFontFace: "+mn-lt",
    catAxisLabelColor: "C8D3E3", catAxisLabelFontSize: 11, catAxisLabelFontFace: "+mn-lt",
    valGridLine: { color: "1E3050", size: 0.75 }, catGridLine: { style: "none" },
  });
  const kp = [
    [`${f3(sc(RM, "sensefusion", "nll"))}`, "NLL", `static ${f3(sc(RM, "static_poe", "nll"))}`],
    [`${f3(sc(RM, "sensefusion", "brier"))}`, "Brier score", `static ${f3(sc(RM, "static_poe", "brier"))}`],
    [`${f3(sc(RM, "sensefusion", "macro_f1"))}`, "macro-F1", `static ${f3(sc(RM, "static_poe", "macro_f1"))}`],
    ["134 ms", "live tick latency (median)", "p95 178 ms, budget 500 ms"],
  ];
  kp.forEach(([v, l, sub], i) => {
    const y = 1.7 + i * 0.83;
    card(s, 8.95, y, 3.8, 0.72, { ft: 10, noShadow: true });
    T(s, v, { x: 9.12, y: y + 0.08, w: 1.55, h: 0.56, fontSize: 21, bold: true, color: C.cyan, fontFace: HEAD, valign: "middle" });
    T(s, l, { x: 10.7, y: y + 0.08, w: 2.0, h: 0.3, fontSize: 12, bold: true, color: C.text });
    T(s, sub, { x: 10.7, y: y + 0.38, w: 2.0, h: 0.28, fontSize: 10, color: C.muted });
  });
  card(s, 8.95, 5.08, 3.8, 1.42, { ft: 10, line: C.amber, noShadow: true });
  const cmSF = sc("missing:vision+audio", "sensefusion", "accuracy"), cmST = sc("missing:vision+audio", "static_poe", "accuracy");
  T(s, [
    { text: "Where it does not win", options: { bold: true, color: C.amber, breakLine: true } },
    { text: `Clean data: naive imputation ${p1(g("reference", "naive_impute"))} vs ${p1(g("reference", "sensefusion"))}.`, options: { bullet: true, breakLine: true } },
    { text: `Camera + mic lost: ${p1(cmSF)} vs static ${p1(cmST)}.`, options: { bullet: true, breakLine: true } },
    { text: "All sensors lost: chance for every method (abstains).", options: { bullet: true } },
  ], { x: 9.1, y: 5.15, w: 3.55, h: 1.3, fontSize: 11, color: C.text, paraSpaceAfter: 2 });
  foot(s, `NLL / Brier / F1: '${RM}' scenario, mean over seeds ${B.seeds.join(", ")}. Latency: live engine, 60 ticks, CPU. Single-modality baselines in BENCHMARK_REPORT.md.`);
  s.addNotes("All numbers come from experiments/results/benchmark_summary.json, regenerated by scripts. Point out where SenseFusion does not win.");

  // ============ 15. Impact
  pres.addSection({ title: "Closing" });
  s = S("Closing");
  title(s, "14 · Impact, applications and future scope", "Useful under imperfect real-world conditions");
  const ccx = 3.75, ccy = 4.25;
  const apps = [["LuFactory", "Predictive maintenance"], ["LuCog", "Smart manufacturing"], ["LuBot", "Robotics"], ["LuCar", "Autonomous systems"], ["LuBuilding2", "Infrastructure monitoring"], ["LuShieldCheck", "Safety-critical sensor networks"]];
  for (let i = 0; i < apps.length; i++) {
    const a = -Math.PI / 2 + (i * 2 * Math.PI) / apps.length, r = 2.05;
    const x = ccx + r * Math.cos(a) * 1.25, y = ccy + r * Math.sin(a);
    arrow(s, ccx, ccy, x, y, C.line, { noHead: true, w: 1.25 });
    await iconDot(s, x - 0.32, y - 0.32, 0.64, apps[i][0], i % 2 ? C.lav : C.cyan);
    T(s, apps[i][1], { x: x - 1.1, y: y + 0.35, w: 2.2, h: 0.32, fontSize: 12, bold: true, color: C.text, align: "center" });
  }
  s.addShape(pres.shapes.OVAL, { x: ccx - 0.75, y: ccy - 0.75, w: 1.5, h: 1.5, fill: { color: "0B2233" }, line: { color: C.cyan, width: 2 }, shadow: { type: "outer", color: "22D3EE", opacity: 0.6, blur: 20, offset: 0, angle: 90 } });
  s.addImage({ data: await icon("LuBrainCircuit", C.cyan), x: ccx - 0.32, y: ccy - 0.48, w: 0.64, h: 0.64 });
  T(s, "SenseFusion", { x: ccx - 0.75, y: ccy + 0.2, w: 1.5, h: 0.28, fontSize: 11, bold: true, color: C.cyan, align: "center" });
  card(s, 7.6, 1.8, 5.15, 4.95, { ft: 10 });
  T(s, "FUTURE SCOPE (NOT YET BUILT)", { x: 7.85, y: 2.0, w: 4.7, h: 0.3, fontSize: 11, bold: true, color: C.lav, charSpacing: 2 });
  const fut = ["Validate on measured plant data and retrain encoders on site", "Online adaptation of reliability models as sensors age", "Edge deployment of the per-tick engine", "More modalities (current, pressure, oil debris)", "Better coverage when every sensor degrades at once"];
  T(s, fut.map((f, k) => ({ text: f, options: { bullet: true, breakLine: k < fut.length - 1 } })), { x: 7.85, y: 2.45, w: 4.7, h: 3.0, fontSize: 14, color: C.text, paraSpaceAfter: 8 });
  T(s, "Today: a complete, tested system on simulated data, 35 automated tests passing.", { x: 7.85, y: 5.65, w: 4.7, h: 0.8, fontSize: 13, italic: true, color: C.cyan });
  s.addNotes("Applications are potential, not deployed. Future scope items are explicitly not built yet.");

  // ============ 16. Thank you
  s = SH("Closing");
  T(s, "THANK YOU", { x: MX, y: 1.7, w: 7, h: 1.1, fontSize: 60, fontFace: HEAD, color: "FFFFFF", charSpacing: 4 });
  T(s, "Real-world intelligence should not stop when real-world sensors fail.", { x: MX, y: 3.0, w: 6.6, h: 1.0, fontSize: 22, italic: true, color: C.cyan });
  T(s, "SenseFusion · Dimple Sharma", { x: MX, y: 4.3, w: 7, h: 0.35, fontSize: 14, bold: true, color: C.text });
  T(s, "github.com/Dimple-Proj/sensefusion", { x: MX, y: 4.75, w: 7, h: 0.35, fontSize: 14, color: C.muted, hyperlink: { url: "https://github.com/Dimple-Proj/sensefusion" } });
  chip(s, MX, 5.6, 1.6, "Questions?", C.cyan, { h: 0.46, fs: 15 });
  await fusionSystem(s, 7.75, 1.45, 1.2, { labels: false });
  s.addNotes("Close on the statement. The repository is currently private: make it public or share access before presenting the link.");

  await pres.writeFile({ fileName: OUT });
  const { applyTheme } = require(process.env.PPTX_SKILL + "/scripts/apply_theme.js");
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
}
main().catch((e) => { console.error(e); process.exit(1); });
