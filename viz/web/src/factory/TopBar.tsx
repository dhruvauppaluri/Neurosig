import { priorsBadgeText, priorsStatusKind, fmtCount, fmtMicrons, fmtNumber, fmtSeconds } from "./format.ts";
import { Metric } from "./ui.tsx";
import { useFactory } from "./hooks.ts";

/** "movement speed" with unit "R^2" becomes "Movement speed R²". */
export function decoderLabel(name: string, unit: string): string {
  const sentence = name.charAt(0).toUpperCase() + name.slice(1);
  const pretty = unit.replace("^2", "²");
  return pretty ? `${sentence} ${pretty}` : sentence;
}

export function TopBar() {
  const sessionId = useFactory((s) => s.sessionId);
  const seed = useFactory((s) => s.seed);
  const options = useFactory((s) => s.options);
  const priorsName = useFactory((s) => s.priorsName);
  const manifest = useFactory((s) => s.manifest);
  const metrics = useFactory((s) => s.metrics);
  const live = useFactory((s) => s.live);

  const priorsStatus = manifest?.priors.status ?? options?.priors.find((p) => p.name === priorsName)?.status ?? "";
  const kind = priorsStatusKind(priorsStatus);
  const decoder = metrics?.decoder;
  const firstDecoder = decoder ? Object.entries(decoder.results)[0] : undefined;
  const det = metrics?.detector;
  const loc = metrics?.localization;

  return (
    <header className="fx-topbar">
      <div className="fx-brand">
        <span className="fx-title">Brain Factory</span>
        <span className="fx-session" title={sessionId ?? undefined}>
          {sessionId ? `session ${sessionId.slice(0, 8)} · seed ${seed ?? "—"}` : "no session"}
        </span>
      </div>
      <span className={`fx-badge is-${kind}`} role="status">
        {priorsBadgeText(kind)}
      </span>
      <div className="fx-metrics" aria-label="Live metrics">
        <Metric label="True spikes" value={fmtCount(det?.n_true)} />
        <Metric label="Detected" value={fmtCount(det?.n_detected)} />
        <Metric label="Precision" value={fmtNumber(det?.precision, 2)} />
        <Metric label="Recall" value={fmtNumber(det?.recall, 2)} />
        <Metric label="F1" value={fmtNumber(det?.f1, 2)} />
        <Metric label="Median µm" value={fmtMicrons(loc?.median_um)} title="Accuracy against simulator ground truth, median" />
        <Metric label="p90 µm" value={fmtMicrons(loc?.p90_um)} title="Accuracy against simulator ground truth, 90th percentile" />
        <Metric
          label="Spike-free null µm"
          value={fmtMicrons(loc?.null_control.median_um)}
          title="Distance from a spike-free-window estimate to the same truth, median"
        />
        {firstDecoder ? (
          <Metric
            label={decoderLabel(firstDecoder[0], firstDecoder[1].unit)}
            value={fmtNumber(firstDecoder[1].score, 2)}
            title={`Chance ${fmtNumber(firstDecoder[1].chance, 2)}. ${decoder?.claim ?? ""}`}
          />
        ) : (
          <Metric label="Decoder" value="n/a" title={decoder?.reason ?? "No decoder result for this session"} />
        )}
        <Metric label="Sim time" value={fmtSeconds(live.playhead)} title="Playhead, simulated seconds" />
        <Metric
          label="Rate"
          value={live.measuredRate === null ? "—" : `${fmtNumber(live.measuredRate, 2)}x`}
          title={`Measured simulated seconds per wall second. Requested ${live.speed}x.`}
        />
      </div>
      <div className="fx-scope">vs simulator ground truth</div>
      {live.spikesDropped > 0 ? (
        <span className="fx-note" title="Frames carry at most 400 spikes; counts and region rates stay exact">
          {fmtCount(live.spikesDropped)} spikes not drawn
        </span>
      ) : null}
    </header>
  );
}

/** Stream and request health, kept out of the top bar so the metrics fit one row. */
export function FooterStats() {
  const live = useFactory((s) => s.live);
  const restLatencyMs = useFactory((s) => s.restLatencyMs);
  const connection = useFactory((s) => s.connection);
  return (
    <div className="fx-footer-stats" aria-label="Stream health">
      <span>
        Late frames <span className={live.lateFrames > 0 ? "fx-warn-text" : ""}>{fmtCount(live.lateFrames)}</span>
      </span>
      <span>REST latency {restLatencyMs === null ? "—" : `${Math.round(restLatencyMs)} ms`}</span>
      <span>Stream {connection}</span>
    </div>
  );
}
