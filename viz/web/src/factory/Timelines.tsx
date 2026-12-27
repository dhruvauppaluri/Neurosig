import { useMemo, useRef, type PointerEvent as ReactPointerEvent, type ReactNode } from "react";
import { LiveCanvas } from "./CanvasBox.tsx";
import {
  drawBackground,
  drawHeatmap,
  drawLabelLine,
  drawLineSeries,
  drawPlayhead,
  drawRasterLane,
  drawTickRow,
  drawTimeAxis,
} from "./canvasDraw.ts";
import { useController, useFactory } from "./hooks.ts";
import { fmtNumber } from "./format.ts";
import { PALETTE } from "./palette.ts";
import { regionBands, regionDepthOrder, rasterRows } from "./lanes.ts";
import { SPEED_STEPS, timeToX, windowFor, xToTime, type TimeWindow } from "./timeAxis.ts";
import { Segmented } from "./ui.tsx";
import type { HeatmapPayload, Manifest, RasterPayload, Timeline } from "./types.ts";
import { layerVisibility } from "./visibility.ts";
import type { FrameLog } from "./frameLog.ts";

const RASTER_HEIGHT = 72;
const TICK_ROW_HEIGHT = 12;
const RATE_HEIGHT = 36;
const LATENT_HEIGHT = 24;
const BEHAVIOR_HEIGHT = 16;
const DRIFT_HEIGHT = 20;
const HEATMAP_HEIGHT = 42;
const HEATMAP_HEIGHT_DETECTOR = 170;   // the detector view drops the truth lanes and gives their room to the trace
const AXIS_HEIGHT = 16;
const CLICK_PX = 4;
const SERIES_COLORS = ["#3fc1b0", "#9fb3bf", "#f0823a", "#d64fb4", "#f2d54e", "#7aa6c2"];

const idCounter = new WeakMap<object, number>();
let nextId = 1;
function idOf(value: object | null | undefined): number {
  if (!value) return 0;
  let id = idCounter.get(value);
  if (id === undefined) {
    id = nextId;
    nextId += 1;
    idCounter.set(value, id);
  }
  return id;
}

const SPEED_OPTIONS = SPEED_STEPS.map((value) => ({ value, label: `${value}x` }));
const WINDOW_OPTIONS: { value: number | null; label: string }[] = [
  { value: null, label: "Whole session" },
  { value: 10, label: "10 s" },
  { value: 2, label: "2 s" },
];

function timelineMeans(timeline: Timeline): [string, number][] {
  return Object.entries(timeline.region_rates_hz)
    .map(([region, series]): [string, number] => [region, series.reduce((sum, v) => sum + v, 0) / Math.max(1, series.length)])
    .sort((a, b) => b[1] - a[1]);
}

function rangeOf(values: readonly number[]): [number, number] {
  let lo = Infinity;
  let hi = -Infinity;
  for (const v of values) {
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  if (!Number.isFinite(lo)) return [0, 1];
  if (lo === hi) return [lo - 1, hi + 1];
  return [lo, hi];
}

/** One clickable tick: its time, and what selecting it opens. */
/** "all" is every detection without its outcome, for the detector view. */
type TickRow = "all" | "tp" | "fp" | "missed";

const ROW_LABEL: Record<TickRow, [string, string]> = {
  all: ["Detections", "Detections"],
  tp: ["TP", "True positive detections"],
  fp: ["FP", "False positive detections"],
  missed: ["Missed", "Missed spikes"],
};

interface Tick {
  t: number;
  select: () => void;
}

/** Ticks for one row. Raster items are authoritative; live samples are added only after the raster's end. */
function rowTimes(raster: RasterPayload | null, log: FrameLog, row: TickRow): number[] {
  const times: number[] = [];
  if (row === "missed") {
    raster?.missed.t.forEach((t) => times.push(t));
    log.missed.forEach((sample) => {
      if (!raster || sample.t > raster.t1) times.push(sample.t);
    });
    return times;
  }
  raster?.detections.t.forEach((t, index) => {
    if (row === "all" || raster.detections.cls[index] === row) times.push(t);
  });
  log.detections.forEach((sample) => {
    if ((row === "all" || sample.cls === row) && (!raster || sample.t > raster.t1)) times.push(sample.t);
  });
  return times;
}

export function Timelines() {
  const controller = useController();
  const manifest = useFactory((s) => s.manifest);
  const timeline = useFactory((s) => s.timeline);
  const raster = useFactory((s) => s.raster);
  const heatmap = useFactory((s) => s.heatmap);
  const heatmapError = useFactory((s) => s.heatmapError);
  const mode = useFactory((s) => s.viewMode);
  const windowLengthS = useFactory((s) => s.windowLengthS);
  const visibleBehavior = useFactory((s) => s.visibleBehavior);
  const heatmapView = useFactory((s) => s.heatmapView);
  const live = useFactory((s) => s.live);
  const connection = useFactory((s) => s.connection);
  const connectionDetail = useFactory((s) => s.connectionDetail);
  const layers = layerVisibility(mode);
  const duration = manifest?.duration_s ?? 0;
  const tickRows: TickRow[] = !layers.detections ? [] : layers.outcomes ? ["tp", "fp", "missed"] : ["all"];
  const heatmapHeight = layers.truthLanes ? HEATMAP_HEIGHT : HEATMAP_HEIGHT_DETECTOR;

  const laneModel = useMemo(() => buildLaneModel(manifest), [manifest]);
  const rateRegions = useMemo(() => (timeline ? timelineMeans(timeline).map(([r]) => r).slice(0, 6) : []), [timeline]);
  const drag = useRef({ active: false, startX: 0 });

  const windowNow = (): TimeWindow =>
    windowFor(duration, controller.store.getState().windowLengthS, controller.drawnPlayhead(performance.now()));

  const scrubStart = (
    event: ReactPointerEvent<HTMLCanvasElement>,
    width: number,
    onClick?: (x: number, window: TimeWindow, width: number) => void,
  ) => {
    if (duration <= 0) return;
    event.currentTarget.setPointerCapture(event.pointerId);
    const rect = event.currentTarget.getBoundingClientRect();
    const x = event.clientX - rect.left;
    drag.current = { active: true, startX: x };
    const window = windowNow();
    if (onClick) onClick(x, window, width);
    else controller.seek(xToTime(x, window, width));
  };
  const scrubMove = (event: ReactPointerEvent<HTMLCanvasElement>, width: number) => {
    if (!drag.current.active) return;
    const rect = event.currentTarget.getBoundingClientRect();
    const x = event.clientX - rect.left;
    controller.seek(xToTime(x, windowNow(), width));
  };
  const scrubEnd = () => {
    drag.current.active = false;
  };

  const liveKey = (): string => {
    const state = controller.store.getState();
    const window = windowNow();
    const pixel = Math.round(controller.drawnPlayhead(performance.now()) * 200);
    return [
      window.t0.toFixed(4),
      window.t1.toFixed(4),
      pixel,
      idOf(state.raster),
      idOf(state.timeline),
      idOf(state.manifest),
      state.viewMode,
      controller.store.log.spikes.size,
      controller.store.log.detections.size,
      controller.store.log.missed.size,
      controller.store.log.framesApplied,
      state.colorBy,
    ].join("|");
  };

  // ---- painters: read the store at paint time -------------------------------

  const paintRaster = (ctx: CanvasRenderingContext2D, width: number, height: number) => {
    const state = controller.store.getState();
    const log = controller.store.log;
    const window = windowNow();
    drawBackground(ctx, width, height);
    if (laneModel.neurons.length === 0) return;
    if (layers.regionRaster) {
      const spikeT: number[] = [...(state.raster?.spikes.t ?? [])];
      const spikeN: number[] = [...(state.raster?.spikes.n ?? [])];
      const coverT = state.raster?.t1 ?? -Infinity;
      log.spikes.forEach((sample) => {
        if (sample.t > coverT && sample.n >= 0) {
          spikeT.push(sample.t);
          spikeN.push(sample.n);
        }
      });
      const bands = regionBands(laneModel.neurons, laneModel.order, height).map((band) => ({
        ...band,
        color: laneModel.colorOfRegion(band.region),
      }));
      drawRasterLane(ctx, width, height, {
        window,
        spikeT,
        spikeN,
        rowOf: laneModel.rowOf,
        rowCount: laneModel.neurons.length,
        colorOf: (n) => laneModel.colorOfNeuron(n),
        bands,
      });
    } else {
      drawLabelLine(ctx, width, height, "Neuron rows are hidden in Detector sees");
    }
    drawPlayhead(ctx, window, width, height, controller.drawnPlayhead(performance.now()));
  };

  const paintTickRow = (ctx: CanvasRenderingContext2D, width: number, height: number, row: TickRow) => {
    const state = controller.store.getState();
    const window = windowNow();
    const visible = row === "missed" ? layers.missedSpikes : layers.detections;
    const color = row === "missed" ? PALETTE.missed : row === "fp" ? PALETTE.detectionFp : PALETTE.detectionTp;
    drawTickRow(ctx, width, height, window, visible ? rowTimes(state.raster, controller.store.log, row) : [], color);
    drawPlayhead(ctx, window, width, height, controller.drawnPlayhead(performance.now()));
  };

  const paintRates = (ctx: CanvasRenderingContext2D, width: number, height: number) => {
    const window = windowNow();
    const series = rateRegions.map((region, index) => ({
      t: timeline?.t ?? [],
      values: timeline?.region_rates_hz[region] ?? [],
      color: SERIES_COLORS[index % SERIES_COLORS.length] ?? PALETTE.accent,
    }));
    const all = series.flatMap((s) => [...s.values]);
    drawLineSeries(ctx, width, height, window, series, [0, rangeOf(all)[1] * 1.1 || 1]);
    drawPlayhead(ctx, window, width, height, controller.drawnPlayhead(performance.now()));
  };

  const paintLatent = (ctx: CanvasRenderingContext2D, width: number, height: number) => {
    const window = windowNow();
    const names = Object.keys(timeline?.latent ?? {}).slice(0, 3);
    const series = names.map((name, index) => ({
      t: timeline?.t ?? [],
      values: timeline?.latent[name] ?? [],
      color: SERIES_COLORS[index % SERIES_COLORS.length] ?? PALETTE.accent,
    }));
    drawLineSeries(ctx, width, height, window, series, rangeOf(series.flatMap((s) => [...s.values])));
    drawPlayhead(ctx, window, width, height, controller.drawnPlayhead(performance.now()));
  };

  const paintBehavior = (ctx: CanvasRenderingContext2D, width: number, height: number, name: string) => {
    const window = windowNow();
    if (name === "licks") {
      drawTickRow(ctx, width, height, window, timeline?.licks ?? [], PALETTE.accent);
    } else {
      const values = timeline?.behavior[name] ?? [];
      drawLineSeries(ctx, width, height, window, [{ t: timeline?.t ?? [], values, color: PALETTE.accent }], rangeOf(values));
    }
    drawPlayhead(ctx, window, width, height, controller.drawnPlayhead(performance.now()));
  };

  const paintDrift = (ctx: CanvasRenderingContext2D, width: number, height: number) => {
    const window = windowNow();
    const drift = manifest?.drift;
    if (drift && drift.t_s.length > 0) {
      drawLineSeries(ctx, width, height, window, [{ t: drift.t_s, values: drift.mid_um, color: PALETTE.muted }], rangeOf(drift.mid_um));
    }
    drawPlayhead(ctx, window, width, height, controller.drawnPlayhead(performance.now()));
  };

  const paintHeatmap = (ctx: CanvasRenderingContext2D, width: number, height: number) => {
    const data: HeatmapPayload | null = controller.store.getState().heatmap;
    drawBackground(ctx, width, height);
    if (!data) return;
    let scale = 0;
    for (const row of data.values_uv) for (const v of row) scale = Math.max(scale, Math.abs(v));
    drawHeatmap(ctx, width, height, data.values_uv, scale);
    drawPlayhead(ctx, { t0: data.t0, t1: data.t1 }, width, height, controller.drawnPlayhead(performance.now()));
  };

  // ---- click selection --------------------------------------------------------

  const clickRaster = (x: number, window: TimeWindow, width: number) => {
    const raw = controller.store.getState().raster;
    if (!raw || !layers.regionRaster) return;
    let best = -1;
    let bestDistance = CLICK_PX + 1;
    raw.spikes.t.forEach((t, index) => {
      if (t < window.t0 || t > window.t1) return;
      const distance = Math.abs(timeToX(t, window, width) - x);
      if (distance < bestDistance) {
        bestDistance = distance;
        best = index;
      }
    });
    if (best >= 0 && bestDistance <= CLICK_PX) {
      const n = raw.spikes.n[best];
      if (n !== undefined) controller.selectNeuron(n);
    }
  };

  /** Clicking a tick opens the event behind it: detections by index, missed spikes by spike index. */
  const clickRow = (x: number, window: TimeWindow, width: number, row: TickRow) => {
    const state = controller.store.getState();
    const log = controller.store.log;
    const candidates: { distance: number; select: () => void }[] = [];
    const consider = (t: number, select: () => void): void => {
      if (t < window.t0 || t > window.t1) return;
      const distance = Math.abs(timeToX(t, window, width) - x);
      if (distance <= CLICK_PX) candidates.push({ distance, select });
    };
    const raw = state.raster;
    // Selecting also moves the playhead to the event, so the scene and close-up show its markers.
    const onEvent = (t: number, select: () => void) => () => {
      controller.seek(t);
      select();
    };
    if (row === "missed") {
      raw?.missed.t.forEach((t, index) => consider(t, onEvent(t, () => controller.selectMissed(raw.missed.s[index] ?? -1))));
      log.missed.forEach((sample) => {
        if (!raw || sample.t > raw.t1) consider(sample.t, onEvent(sample.t, () => controller.selectMissed(sample.s)));
      });
    } else {
      raw?.detections.t.forEach((t, index) => {
        if (row !== "all" && raw.detections.cls[index] !== row) return;
        consider(t, onEvent(t, () => controller.selectDetection(raw.detections.k[index] ?? -1)));
      });
      log.detections.forEach((sample) => {
        if ((row === "all" || sample.cls === row) && (!raw || sample.t > raw.t1)) {
          consider(sample.t, onEvent(sample.t, () => controller.selectDetection(sample.k)));
        }
      });
    }
    candidates.sort((a, b) => a.distance - b.distance);
    candidates[0]?.select();
  };

  return (
    <section className="fx-timelines" aria-label="Timelines">
      <div className="fx-transport">
        <button
          type="button"
          className="fx-primary"
          aria-label={live.playing ? "Pause" : "Play"}
          onClick={() => controller.togglePlay()}
          disabled={!manifest}
        >
          {live.playing ? "Pause" : "Play"}
        </button>
        <button type="button" aria-label="Step back 0.1 s" onClick={() => controller.step(-0.1)} disabled={!manifest}>
          &lt; 0.1 s
        </button>
        <button type="button" aria-label="Step forward 0.1 s" onClick={() => controller.step(0.1)} disabled={!manifest}>
          0.1 s &gt;
        </button>
        <span className="fx-num fx-playhead">{fmtNumber(live.playhead, 3)} s</span>
        <label className="fx-inline-select">
          Simulated s per s
          <select
            aria-label="Playback speed, simulated seconds per second"
            value={live.speed}
            onChange={(event) => controller.setSpeed(Number(event.target.value))}
          >
            {SPEED_OPTIONS.map((option) => (
              <option key={option.value} value={option.value}>
                {option.label}
              </option>
            ))}
          </select>
        </label>
        <Segmented label="Raster window" options={WINDOW_OPTIONS} value={windowLengthS} onChange={(v) => controller.setWindowLength(v)} />
        <Segmented
          label="Heatmap view"
          options={[
            { value: "filtered" as const, label: "Filtered" },
            { value: "raw" as const, label: "Raw" },
          ]}
          value={heatmapView}
          onChange={(v) => controller.setHeatmapView(v)}
        />
        {timeline ? (
          <details className="fx-dropdown">
            <summary>Behaviour lanes, {visibleBehavior.length} shown</summary>
            <div className="fx-dropdown-body">
              {Object.keys(timeline.behavior).map((name) => (
                <label key={name} className="fx-chip-check">
                  <input
                    type="checkbox"
                    checked={visibleBehavior.includes(name)}
                    onChange={(event) =>
                      controller.store.patch(
                        {
                          visibleBehavior: event.target.checked
                            ? [...visibleBehavior, name]
                            : visibleBehavior.filter((item) => item !== name),
                        },
                        true,
                      )
                    }
                  />
                  {name}
                </label>
              ))}
            </div>
          </details>
        ) : null}
        <span className="fx-muted fx-transport-status" role="status">
          {live.waitingReason && live.waitingReason.includes("waiting")
            ? `Playback waits at the processed frontier, ${fmtNumber(live.processedUntil, 2)} s.`
            : ""}
          {connection === "reconnecting" ? ` Reconnecting${connectionDetail ? ` (${connectionDetail})` : ""}.` : ""}
          {connection === "closed" ? " Stream closed." : ""}
        </span>
      </div>

      {!manifest || !timeline ? (
        <p className="fx-muted fx-empty">Timelines appear when a session is ready. Playback can start during processing; it waits at the processed frontier.</p>
      ) : (
        <>
          <Lane label="" height={AXIS_HEIGHT}>
            <LiveCanvas
              height={AXIS_HEIGHT}
              label="Time axis"
              keyOf={liveKey}
              paint={({ ctx, width, height }) => {
                drawBackground(ctx, width, height);
                drawTimeAxis(ctx, windowNow(), width, height);
              }}
              onPointerDown={(event, width) => scrubStart(event, width)}
              onPointerMove={scrubMove}
              onPointerUp={scrubEnd}
            />
          </Lane>

          {layers.truthLanes ? (
            <>
          <Lane label="Spikes by region" sub="depth order" height={RASTER_HEIGHT}>
            <LiveCanvas
              height={RASTER_HEIGHT}
              label="Spike raster grouped by region, depth ordered"
              keyOf={liveKey}
              paint={({ ctx, width, height }) => paintRaster(ctx, width, height)}
              onPointerDown={(event, width) => scrubStart(event, width, clickRaster)}
              onPointerMove={scrubMove}
              onPointerUp={scrubEnd}
            />
          </Lane>
            </>
          ) : null}

          {tickRows.map((row) => (
            <Lane key={row} label={ROW_LABEL[row][0]} height={TICK_ROW_HEIGHT}>
              <LiveCanvas
                height={TICK_ROW_HEIGHT}
                label={ROW_LABEL[row][1]}
                keyOf={liveKey}
                paint={({ ctx, width, height }) => paintTickRow(ctx, width, height, row)}
                onPointerDown={(event, width) => scrubStart(event, width, (x, window, w) => clickRow(x, window, w, row))}
                onPointerMove={scrubMove}
                onPointerUp={scrubEnd}
              />
            </Lane>
          ))}

          {layers.truthLanes ? (
            <>
          <Lane
            label="Population rate, Hz"
            height={RATE_HEIGHT}
            legend={
              <span className="fx-lane-legend">
                {rateRegions.map((region, index) => (
                  <span key={region} style={{ color: SERIES_COLORS[index % SERIES_COLORS.length] }}>
                    {region}
                  </span>
                ))}
              </span>
            }
          >
            <LiveCanvas
              height={RATE_HEIGHT}
              label="Population rate by region"
              keyOf={liveKey}
              paint={({ ctx, width, height }) => paintRates(ctx, width, height)}
              onPointerDown={(event, width) => scrubStart(event, width)}
              onPointerMove={scrubMove}
              onPointerUp={scrubEnd}
            />
          </Lane>

          <Lane label="Latent factors" height={LATENT_HEIGHT}>
            <LiveCanvas
              height={LATENT_HEIGHT}
              label="Latent factors"
              keyOf={liveKey}
              paint={({ ctx, width, height }) => paintLatent(ctx, width, height)}
              onPointerDown={(event, width) => scrubStart(event, width)}
              onPointerMove={scrubMove}
              onPointerUp={scrubEnd}
            />
          </Lane>
            </>
          ) : null}

          {Object.keys(timeline.behavior)
            .filter((name) => visibleBehavior.includes(name))
            .map((name) => (
              <Lane key={name} label={name} sub={timeline.units[name] ?? ""} height={BEHAVIOR_HEIGHT}>
                <LiveCanvas
                  height={BEHAVIOR_HEIGHT}
                  label={`Behaviour ${name}`}
                  keyOf={liveKey}
                  paint={({ ctx, width, height }) => paintBehavior(ctx, width, height, name)}
                  onPointerDown={(event, width) => scrubStart(event, width)}
                  onPointerMove={scrubMove}
                  onPointerUp={scrubEnd}
                />
              </Lane>
            ))}

          {layers.truthLanes ? (
            <>
          <Lane label="Drift, µm" sub="mid shank" height={DRIFT_HEIGHT}>
            <LiveCanvas
              height={DRIFT_HEIGHT}
              label="Probe drift at mid shank"
              keyOf={liveKey}
              paint={({ ctx, width, height }) => paintDrift(ctx, width, height)}
              onPointerDown={(event, width) => scrubStart(event, width)}
              onPointerMove={scrubMove}
              onPointerUp={scrubEnd}
            />
          </Lane>
            </>
          ) : null}

          <Lane label={`Channels, ±0.25 s`} sub={heatmap ? `${heatmap.channels.length} ch, ${heatmapView}` : heatmapError ?? "loading"} height={heatmapHeight}>
            <LiveCanvas
              height={heatmapHeight}
              label="Channel by time heatmap around the playhead, signed extreme per bin"
              keyOf={() => `${idOf(controller.store.getState().heatmap)}|${Math.round(controller.drawnPlayhead(performance.now()) * 1000)}`}
              paint={({ ctx, width, height }) => paintHeatmap(ctx, width, height)}
              onPointerDown={(event, width) => scrubStart(event, width)}
              onPointerMove={scrubMove}
              onPointerUp={scrubEnd}
            />
          </Lane>
        </>
      )}
    </section>
  );
}

function Lane({
  label,
  sub,
  height,
  legend,
  children,
}: {
  label: string;
  sub?: string;
  height: number;
  legend?: ReactNode;
  children: ReactNode;
}) {
  return (
    <div className="fx-lane-row" style={{ minHeight: height }}>
      <span className="fx-lane-head">
        {label}
        {sub ? <span className="fx-lane-sub">{sub}</span> : null}
        {legend}
      </span>
      {children}
    </div>
  );
}

interface LaneModel {
  neurons: { id: number; region: string }[];
  order: string[];
  rowOf: Map<number, number>;
  colorOfRegion: (region: string) => string;
  colorOfNeuron: (n: number) => string;
}

function buildLaneModel(manifest: Manifest | null): LaneModel {
  if (!manifest) {
    return { neurons: [], order: [], rowOf: new Map(), colorOfRegion: () => PALETTE.muted, colorOfNeuron: () => PALETTE.muted };
  }
  const neurons = manifest.neurons.id.map((id, index) => ({ id, region: manifest.neurons.region[index] ?? "" }));
  const order = regionDepthOrder(manifest.probe.segments);
  const colors = new Map<string, string>();
  for (const region of manifest.regions) colors.set(region.name, region.color);
  const byId = new Map<number, string>();
  for (const neuron of neurons) byId.set(neuron.id, colors.get(neuron.region) ?? PALETTE.muted);
  return {
    neurons,
    order,
    rowOf: rasterRows(neurons, order),
    colorOfRegion: (region: string) => colors.get(region) ?? PALETTE.muted,
    colorOfNeuron: (n: number) => byId.get(n) ?? PALETTE.muted,
  };
}
