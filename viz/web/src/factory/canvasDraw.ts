// Canvas drawing for the timeline lanes, the snippet and the heatmap. Each function takes already-fetched data.
import { timeToX, type TimeWindow } from "./timeAxis.ts";
import { PALETTE, mixHex } from "./palette.ts";
import { tickHistogram } from "./lanes.ts";

export function drawBackground(ctx: CanvasRenderingContext2D, width: number, height: number): void {
  ctx.fillStyle = PALETTE.bg;
  ctx.fillRect(0, 0, width, height);
}

export function drawPlayhead(ctx: CanvasRenderingContext2D, window: TimeWindow, width: number, height: number, t: number): void {
  if (t < window.t0 || t > window.t1) return;
  const x = Math.round(timeToX(t, window, width)) + 0.5;
  ctx.strokeStyle = PALETTE.text;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(x, 0);
  ctx.lineTo(x, height);
  ctx.stroke();
}

/** Tick spacing from a 1-2-5 sequence so that roughly `targetCount` ticks fit. */
export function niceStep(span: number, targetCount: number): number {
  const raw = span / Math.max(1, targetCount);
  const magnitude = 10 ** Math.floor(Math.log10(raw));
  const normalized = raw / magnitude;
  const nice = normalized <= 1 ? 1 : normalized <= 2 ? 2 : normalized <= 5 ? 5 : 10;
  return nice * magnitude;
}

export function drawTimeAxis(ctx: CanvasRenderingContext2D, window: TimeWindow, width: number, height: number): void {
  const step = niceStep(window.t1 - window.t0, Math.floor(width / 90));
  ctx.font = "11px 'IBM Plex Sans', 'Segoe UI', sans-serif";
  ctx.fillStyle = PALETTE.muted;
  ctx.strokeStyle = PALETTE.lineStrong;
  ctx.lineWidth = 1;
  ctx.textBaseline = "top";
  const first = Math.ceil(window.t0 / step) * step;
  for (let t = first; t <= window.t1 + 1e-9; t += step) {
    const x = Math.round(timeToX(t, window, width)) + 0.5;
    ctx.beginPath();
    ctx.moveTo(x, height - 5);
    ctx.lineTo(x, height);
    ctx.stroke();
    ctx.fillText(`${Number(t.toFixed(3))} s`, x + 3, 2);
  }
  ctx.beginPath();
  ctx.moveTo(0, height - 0.5);
  ctx.lineTo(width, height - 0.5);
  ctx.stroke();
}

export interface RasterInput {
  window: TimeWindow;
  spikeT: readonly number[];
  spikeN: readonly number[];
  /** Row of each neuron id, from rasterRows(). */
  rowOf: ReadonlyMap<number, number>;
  rowCount: number;
  colorOf: (neuron: number) => string;
  bands: readonly { region: string; top: number; height: number; color: string }[];
}

export function drawRasterLane(ctx: CanvasRenderingContext2D, width: number, height: number, input: RasterInput): void {
  drawBackground(ctx, width, height);
  const rowsTotal = Math.max(1, input.rowCount);
  const rowPx = Math.max(1, height / rowsTotal);
  for (const band of input.bands) {
    ctx.fillStyle = band.color;
    ctx.globalAlpha = 0.07;
    ctx.fillRect(0, band.top, width, band.height);
    ctx.globalAlpha = 1;
    if (band.height >= 9) {
      ctx.fillStyle = band.color;
      ctx.font = "10px 'IBM Plex Sans', 'Segoe UI', sans-serif";
      ctx.textBaseline = "top";
      ctx.fillText(band.region, 4, band.top + 1);
    }
  }
  const { window } = input;
  for (let i = 0; i < input.spikeT.length; i += 1) {
    const t = input.spikeT[i] ?? 0;
    if (t < window.t0 || t > window.t1) continue;
    const row = input.rowOf.get(input.spikeN[i] ?? -1);
    if (row === undefined) continue;
    const x = timeToX(t, window, width);
    const y = (row / rowsTotal) * height;
    ctx.fillStyle = input.colorOf(input.spikeN[i] ?? -1);
    ctx.fillRect(x, y, 1.2, rowPx);
  }
}

export interface DetectionMark {
  t: number;
  cls: "tp" | "fp" | "fn";
}

/** Detections as small diamonds (tp teal, fp orange) and missed spikes as magenta rings. Shape carries meaning too. */
export function drawDetectionLane(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  window: TimeWindow,
  marks: readonly DetectionMark[],
): void {
  drawBackground(ctx, width, height);
  const cy = height / 2;
  for (const mark of marks) {
    if (mark.t < window.t0 || mark.t > window.t1) continue;
    const x = timeToX(mark.t, window, width);
    if (mark.cls === "fn") {
      ctx.strokeStyle = PALETTE.missed;
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.arc(x, cy, 3, 0, Math.PI * 2);
      ctx.stroke();
      continue;
    }
    ctx.fillStyle = mark.cls === "tp" ? PALETTE.detectionTp : PALETTE.detectionFp;
    ctx.beginPath();
    ctx.moveTo(x, cy - 4);
    ctx.lineTo(x + 3, cy);
    ctx.lineTo(x, cy + 4);
    ctx.lineTo(x - 3, cy);
    ctx.closePath();
    ctx.fill();
  }
}

export interface SeriesInput {
  t: readonly number[];
  values: readonly number[];
  color: string;
  dashed?: boolean;
}

/** Line plot of several series on one shared y range. The range is fixed per lane, not per window. */
export function drawLineSeries(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  window: TimeWindow,
  series: readonly SeriesInput[],
  yRange: [number, number],
): void {
  drawBackground(ctx, width, height);
  const [lo, hi] = yRange;
  const span = hi - lo || 1;
  const pad = 3;
  ctx.lineWidth = 1.2;
  for (const line of series) {
    ctx.strokeStyle = line.color;
    ctx.setLineDash(line.dashed ? [3, 3] : []);
    ctx.beginPath();
    let started = false;
    for (let i = 0; i < line.t.length; i += 1) {
      const t = line.t[i] ?? 0;
      if (t < window.t0 || t > window.t1) continue;
      const x = timeToX(t, window, width);
      const v = line.values[i] ?? 0;
      const y = pad + (1 - (v - lo) / span) * (height - 2 * pad);
      if (started) ctx.lineTo(x, y);
      else ctx.moveTo(x, y);
      started = true;
    }
    ctx.stroke();
  }
  ctx.setLineDash([]);
}

export function drawTickRow(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  window: TimeWindow,
  times: readonly number[],
  color: string,
): void {
  drawBackground(ctx, width, height);
  ctx.fillStyle = color;
  const counts = tickHistogram(times, window, width);
  if (counts) {
    const peak = Math.max(...counts);
    const binW = width / counts.length;
    counts.forEach((count, bin) => {
      const barH = (count / peak) * (height - 1);
      ctx.fillRect(bin * binW, height - barH, binW, barH);
    });
    return;
  }
  for (const t of times) {
    if (t < window.t0 || t > window.t1) continue;
    ctx.fillRect(timeToX(t, window, width), 2, 1.2, height - 4);
  }
}

export function drawLabelLine(ctx: CanvasRenderingContext2D, width: number, height: number, text: string): void {
  ctx.font = "10px 'IBM Plex Sans', 'Segoe UI', sans-serif";
  ctx.fillStyle = PALETTE.faint;
  ctx.textBaseline = "middle";
  ctx.fillText(text, 4, height / 2);
  void width;
}

/** Heatmap: rows are channels, columns are bins. Teal is a negative extreme, grey is positive. */
export function heatColor(value: number, scale: number): string {
  if (scale <= 0) return PALETTE.bg;
  const k = Math.min(1, Math.abs(value) / scale);
  return value < 0 ? mixHex(PALETTE.bg, PALETTE.accent, k) : mixHex(PALETTE.bg, "#c9d3da", k * 0.6);
}

export function drawHeatmap(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  values: readonly (readonly number[])[],
  scale: number,
): void {
  drawBackground(ctx, width, height);
  const rows = values.length;
  if (rows === 0) return;
  const cols = values[0]?.length ?? 0;
  if (cols === 0) return;
  const cellW = width / cols;
  const cellH = height / rows;
  for (let r = 0; r < rows; r += 1) {
    const row = values[r] ?? [];
    for (let c = 0; c < cols; c += 1) {
      ctx.fillStyle = heatColor(row[c] ?? 0, scale);
      ctx.fillRect(c * cellW, r * cellH, cellW + 0.5, cellH + 0.5);
    }
  }
}

export function drawSnippet(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  snippet: { channels: readonly number[]; y_um: readonly number[]; uv: readonly (readonly number[])[] },
  peakChannel: number,
): void {
  drawBackground(ctx, width, height);
  const channelCount = snippet.channels.length;
  if (channelCount === 0 || snippet.uv.length === 0) return;
  const order = snippet.channels
    .map((channel, index) => ({ channel, index, y: snippet.y_um[index] ?? 0 }))
    .sort((a, b) => b.y - a.y);
  let maxAbs = 1;
  for (const sample of snippet.uv) for (const v of sample) maxAbs = Math.max(maxAbs, Math.abs(v));
  const rowH = height / channelCount;
  const samples = snippet.uv.length;
  order.forEach((entry, row) => {
    const centre = (row + 0.5) * rowH;
    ctx.strokeStyle = entry.channel === peakChannel ? PALETTE.accent : PALETTE.muted;
    ctx.lineWidth = entry.channel === peakChannel ? 1.4 : 1;
    ctx.beginPath();
    for (let s = 0; s < samples; s += 1) {
      const v = snippet.uv[s]?.[entry.index] ?? 0;
      const x = (s / Math.max(1, samples - 1)) * width;
      const y = centre - (v / maxAbs) * rowH * 0.45;
      if (s === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  });
}

export function drawFootprint(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  values: readonly number[],
  peakIndex: number,
): void {
  drawBackground(ctx, width, height);
  if (values.length === 0) return;
  const maxAbs = Math.max(1e-9, ...values.map((v) => Math.abs(v)));
  const barW = width / values.length;
  values.forEach((v, i) => {
    const h = (Math.abs(v) / maxAbs) * (height - 4);
    ctx.fillStyle = i === peakIndex ? PALETTE.accent : PALETTE.muted;
    ctx.fillRect(i * barW + 1, height - h, Math.max(1, barW - 2), h);
  });
}
