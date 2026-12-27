import { useEffect, useRef } from "react";
import { CanvasBox } from "./CanvasBox.tsx";
import { drawFootprint, drawSnippet } from "./canvasDraw.ts";
import { useController, useFactory } from "./hooks.ts";
import { fmtCount, fmtMicrons, fmtNumber, fmtVec } from "./format.ts";
import { PALETTE } from "./palette.ts";
import { KeyValue, Section } from "./ui.tsx";
import type { EventDetail, NeuronDetail } from "./types.ts";

const CLASS_LABEL: Record<EventDetail["cls"], string> = {
  tp: "True positive",
  fp: "False positive",
  fn: "Missed spike (FN)",
};

export function EventBadge({ cls }: { cls: EventDetail["cls"] }) {
  const shape =
    cls === "fn" ? (
      <svg width="14" height="14" aria-hidden="true"><circle cx="7" cy="7" r="5" fill="none" stroke={PALETTE.missed} strokeWidth="2" /></svg>
    ) : (
      <svg width="14" height="14" aria-hidden="true"><path d="M7 1 L13 7 L7 13 L1 7 Z" fill={cls === "tp" ? PALETTE.detectionTp : PALETTE.detectionFp} /></svg>
    );
  return (
    <span className="fx-event-badge">
      {shape}
      {CLASS_LABEL[cls]}
    </span>
  );
}

/** Error row text. A truth position with no estimate is "not localized", not missing truth. */
export function errorText(detail: EventDetail): string {
  if (detail.error_um !== null) return `${fmtMicrons(detail.error_um)} µm`;
  if (detail.estimate_xyz_um === null && detail.truth_xyz_um !== null) return "not localized";
  if (detail.truth_xyz_um === null) return "no truth";
  return "—";
}

function NeuronView({ detail }: { detail: NeuronDetail }) {
  const controller = useController();
  const columns = Object.entries(detail.columns).map(([key, value]): [string, string] => [key, String(value ?? "—")]);
  return (
    <Section title={`Neuron ${detail.id}`}>
      <KeyValue
        rows={[
          ["Region", detail.region],
          ["Class", detail.cls],
          ["Base rate", `${fmtNumber(detail.base_rate_hz, 2)} Hz`],
          ["Amplitude", `${fmtNumber(detail.amplitude_uv, 1)} µV`],
          ["SNR", fmtNumber(detail.snr, 2)],
          [`Rate now (${detail.rate_window_s} s)`, `${fmtNumber(detail.rate_now_hz, 2)} Hz`],
          ["Spikes, total", fmtCount(detail.n_spikes)],
          ["Detected", fmtCount(detail.n_detected)],
          ["Probe frame, µm", fmtVec(detail.xyz_um)],
          ["CCF, µm", fmtVec(detail.ccf_um)],
          ...columns,
        ]}
      />
      <div className="fx-subhead">Recent spikes</div>
      <div className="fx-chips">
        {detail.recent_spikes_s.slice(-20).map((t, index) => (
          <button key={`${t}-${index}`} type="button" className="fx-chip" onClick={() => controller.seek(t)}>
            {fmtNumber(t, 3)} s
          </button>
        ))}
        {detail.recent_spikes_s.length === 0 ? <span className="fx-muted">None before the playhead</span> : null}
      </div>
    </Section>
  );
}

function EventView({ detail }: { detail: EventDetail }) {
  // The detector view must not show what only the simulator knows.
  const known = useFactory((s) => s.viewMode) !== "detector";
  const snippetKey = `${detail.index}-${detail.cls}-${detail.t_s}`;
  const footprintKey = `fp-${snippetKey}`;
  const snippet = detail.snippet;
  const peakIndex = snippet.channels.indexOf(detail.peak_channel);
  return (
    <Section title="Event">
      <div className="fx-row fx-space">
        {known ? <EventBadge cls={detail.cls} /> : <span className="fx-event-badge">Detection</span>}
        <span className="fx-num fx-muted">#{detail.index}</span>
      </div>
      {known && detail.reason ? <p className="fx-reason">{detail.reason}</p> : null}
      <KeyValue
        rows={[
          ["Time", `${fmtNumber(detail.t_s, 4)} s`],
          ["Peak channel", String(detail.peak_channel)],
          ["Score", detail.score_sigma === null ? "—" : `${fmtNumber(detail.score_sigma, 1)} sigma`],
          ...(known
            ? ([
                ["Neuron", detail.neuron_id === null ? "—" : String(detail.neuron_id)],
                ["Region", detail.region ?? "—"],
                ["SNR", fmtNumber(detail.snr, 2)],
              ] as [string, string][])
            : []),
          ["Amplitude", `${fmtNumber(detail.amplitude_uv, 1)} µV`],
        ]}
      />
      <table className="fx-table" aria-label="Truth, estimate and null estimate">
        <thead>
          <tr>
            <th scope="col">Source</th>
            <th scope="col">Position, probe µm</th>
          </tr>
        </thead>
        <tbody>
          {known ? (
            <tr>
              <th scope="row">Truth</th>
              <td>{fmtVec(detail.truth_xyz_um)}</td>
            </tr>
          ) : null}
          <tr>
            <th scope="row">Estimate</th>
            <td>{fmtVec(detail.estimate_xyz_um)}</td>
          </tr>
          <tr>
            <th scope="row">Null estimate</th>
            <td>{fmtVec(detail.null_estimate_xyz_um)}</td>
          </tr>
        </tbody>
      </table>
      {known ? (
        <div className="fx-kv-row fx-error-line">
          <span>Error vs simulator ground truth</span>
          <span className="fx-num">{errorText(detail)}</span>
        </div>
      ) : null}
      <div className="fx-subhead">Snippet, {snippet.channels.length} channels, depth order</div>
      <CanvasBox
        height={170}
        paintKey={snippetKey}
        label="Voltage snippet traces"
        paint={({ ctx, width, height }) => drawSnippet(ctx, width, height, snippet, detail.peak_channel)}
      />
      <div className="fx-subhead">Footprint, peak per channel</div>
      <CanvasBox
        height={44}
        paintKey={footprintKey}
        label="Footprint bars"
        paint={({ ctx, width, height }) => drawFootprint(ctx, width, height, detail.footprint_uv, peakIndex)}
      />
    </Section>
  );
}

export function Inspector() {
  const controller = useController();
  const selection = useFactory((s) => s.selection);
  const neuron = useFactory((s) => s.neuronDetail);
  const event = useFactory((s) => s.eventDetail);
  const error = useFactory((s) => s.detailError);
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    ref.current?.scrollTo({ top: 0 });
  }, [selection]);

  return (
    <aside className="fx-panel fx-inspector" aria-label="Inspector" ref={ref}>
      <div className="fx-row fx-space">
        <h2 className="fx-h2">Inspector</h2>
        {selection ? (
          <button type="button" onClick={() => controller.clearSelection()}>
            Clear
          </button>
        ) : null}
      </div>
      {!selection ? (
        <p className="fx-muted">
          Click a neuron, detection or missed spike in the timelines or the scene to inspect it here.
        </p>
      ) : null}
      {error ? <p className="fx-error" role="alert">{error}</p> : null}
      {selection?.kind === "neuron" && neuron ? <NeuronView detail={neuron} /> : null}
      {selection?.kind === "neuron" && !neuron && !error ? <p className="fx-muted">Loading neuron</p> : null}
      {selection && selection.kind !== "neuron" && event ? <EventView detail={event} /> : null}
      {selection && selection.kind !== "neuron" && !event && !error ? <p className="fx-muted">Loading event</p> : null}
    </aside>
  );
}
