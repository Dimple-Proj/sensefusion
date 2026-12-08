import { PageHeader } from "../App";
import { MatrixCanvas, Spectrum, Waveform } from "../charts/SignalViews";
import { SensorStatusCard } from "../components/domain";
import { Empty, KV, MOD_COLOR, MOD_LABEL, Panel, pretty } from "../components/ui";
import { useStream } from "../hooks/useStream";
import type { Modality, SensorFrame } from "../types/frame";
import { MODALITIES } from "../types/frame";
import { ControlBar } from "../features/ControlBar";

function Offline({ s }: { s: SensorFrame }) {
  return (
    <div className="flex h-[200px] flex-col items-center justify-center rounded-md border border-dashed border-rose-500/40 bg-rose-500/5 text-xs text-rose-200">
      <div className="font-semibold">NO SIGNAL</div>
      <div className="mt-1 text-rose-300/70">Nothing is displayed for this sensor: the system does not fabricate missing observations.</div>
      {s.lifecycle.outage_start && <div className="num mt-1 text-slate-400">offline since tick {s.lifecycle.outage_start}</div>}
    </div>
  );
}

function SensorPanel({ m, s }: { m: Modality; s: SensorFrame }) {
  const v = s.viz;
  return (
    <Panel title={<span style={{ color: MOD_COLOR[m] }}>{MOD_LABEL[m]} — incoming data</span>} className="col-span-12">
      <div className="grid grid-cols-12 gap-4">
        <div className="col-span-12 lg:col-span-6">
          {!s.present ? <Offline s={s} /> : m === "vision" ? (
            <div className="flex gap-3">
              <MatrixCanvas data={v.frame} h={64} w={64} className="h-[230px] w-[230px] rounded border border-ink-700" />
              <div className="text-[11px] text-slate-400">
                <div className="mb-1 font-semibold text-slate-300">Thermal frame (64×64)</div>
                <div>Colour = radiometric temperature, 10–104 °C.</div>
                <div>Grey hatching = dropped pixels (never inpainted for display).</div>
                <div className="mt-2">Top rows are the radiometric reference region used for drift detection and re-zeroing.</div>
              </div>
            </div>
          ) : m === "audio" ? (
            <div className="space-y-2">
              <div className="text-[10px] text-slate-500">Waveform (first 0.25 s)</div>
              <Waveform data={v.waveform} color={MOD_COLOR[m]} height={70} />
              <div className="text-[10px] text-slate-500">Log-mel spectrogram (64 mel × {v.logmel_shape?.[1]} frames, 20 Hz–8 kHz)</div>
              <MatrixCanvas data={v.logmel} h={v.logmel_shape?.[0] ?? 64} w={v.logmel_shape?.[1] ?? 47} kind="viridis" className="h-[120px] w-full rounded border border-ink-700" />
            </div>
          ) : (
            <div className="space-y-2">
              <div className="text-[10px] text-slate-500">Acceleration (first 0.25 s, gaps = missing samples)</div>
              <Waveform data={v.waveform} color={MOD_COLOR[m]} height={80} />
              <div className="text-[10px] text-slate-500">Amplitude spectrum 0–2 kHz (1×, 100 Hz electrical, bearing resonance ≈1.6 kHz)</div>
              <Spectrum data={v.spectrum} hzPerBin={v.spectrum_hz_per_bin} color={MOD_COLOR[m]} />
            </div>
          )}
        </div>
        <div className="col-span-12 lg:col-span-3">
          <div className="panel-title mb-1">Extracted features</div>
          {v.features ? (
            <div className="max-h-[230px] overflow-y-auto pr-1">
              {Object.entries(v.features).map(([k, x]) => <KV key={k} k={pretty(k)} v={x.toFixed(3)} />)}
            </div>
          ) : <div className="text-xs text-slate-500">—</div>}
        </div>
        <div className="col-span-12 space-y-3 lg:col-span-3">
          <SensorStatusCard m={m} s={s} compact />
          <div>
            <div className="panel-title mb-1">Signal quality indicators</div>
            {Object.entries(s.quality).map(([k, x]) => <KV key={k} k={pretty(k)} v={x.toFixed(3)} />)}
            <KV k="ensemble entropy" v={s.uncertainty.entropy.toFixed(3)} />
            <KV k="epistemic (MI)" v={s.uncertainty.epistemic.toFixed(4)} />
          </div>
        </div>
      </div>
    </Panel>
  );
}

export default function Monitor() {
  const { frame: f } = useStream();
  if (!f) return <><PageHeader title="Multimodal Sensor Monitor" sub="" /><Empty>Waiting for stream…</Empty></>;
  return (
    <>
      <PageHeader title="Multimodal Sensor Monitor" sub="Raw incoming data, extracted features, measured quality, reliability and fusion contribution per modality" right={<ControlBar />} />
      <div className="grid grid-cols-12 gap-5 px-8 py-6">
        {MODALITIES.map((m) => <SensorPanel key={m} m={m} s={f.sensors[m]} />)}
      </div>
    </>
  );
}
