// Pure layout helpers for the timeline lanes and scene. Drawing code lives in canvasDraw.ts.
import type { ProbeSite } from "./types.ts";

export interface SegmentLike {
  region: string;
  y_lo_um: number;
  y_hi_um: number;
}

/** Regions ordered shallowest first. Shallow means higher along the probe (larger y), so sort by y_lo descending. */
export function regionDepthOrder(segments: readonly SegmentLike[]): string[] {
  const best = new Map<string, number>();
  for (const segment of segments) {
    const previous = best.get(segment.region);
    if (previous === undefined || segment.y_lo_um > previous) best.set(segment.region, segment.y_lo_um);
  }
  return [...best.entries()].sort((a, b) => b[1] - a[1]).map(([region]) => region);
}

export interface NeuronLike {
  id: number;
  region: string;
}

/** One raster row per neuron. Rows are grouped by region in depth order, then by neuron id. */
export function rasterRows(neurons: readonly NeuronLike[], regionOrder: readonly string[]): Map<number, number> {
  const rank = new Map<string, number>();
  regionOrder.forEach((region, index) => rank.set(region, index));
  const unknownRank = regionOrder.length;
  const sorted = [...neurons].sort((a, b) => {
    const ra = rank.get(a.region) ?? unknownRank;
    const rb = rank.get(b.region) ?? unknownRank;
    return ra !== rb ? ra - rb : a.id - b.id;
  });
  const rows = new Map<number, number>();
  sorted.forEach((neuron, row) => rows.set(neuron.id, row));
  return rows;
}

/** Start and length (px) of each region's band in a raster of `heightPx`, proportional to neuron count. */
export function regionBands(
  neurons: readonly NeuronLike[],
  regionOrder: readonly string[],
  heightPx: number,
): { region: string; top: number; height: number }[] {
  const counts = new Map<string, number>();
  for (const neuron of neurons) counts.set(neuron.region, (counts.get(neuron.region) ?? 0) + 1);
  const total = neurons.length;
  let top = 0;
  return regionOrder
    .filter((region) => counts.has(region))
    .map((region) => {
      const height = total > 0 ? (((counts.get(region) ?? 0) / total) * heightPx) : 0;
      const band = { region, top, height };
      top += height;
      return band;
    });
}

/** Sites with status flags mapped to a display colour key. Dead is dark, noisy is amber, good is neutral. */
export function siteColorKey(site: Pick<ProbeSite, "status">): "good" | "dead" | "noisy" {
  return site.status;
}

/** Recent items: those with t in (playhead - spanS, playhead]. */
export function isRecent(t: number, playhead: number, spanS: number): boolean {
  return t <= playhead && t > playhead - spanS;
}

/** Nearest item index within `tolerancePx` of x, or -1. `xs` must be sorted. */
export function nearestWithin(xs: readonly number[], x: number, tolerancePx: number): number {
  if (xs.length === 0) return -1;
  let lo = 0;
  let hi = xs.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if ((xs[mid] ?? 0) < x) lo = mid + 1;
    else hi = mid;
  }
  let best = lo;
  if (lo > 0 && Math.abs((xs[lo - 1] ?? 0) - x) < Math.abs((xs[lo] ?? 0) - x)) best = lo - 1;
  return Math.abs((xs[best] ?? 0) - x) <= tolerancePx ? best : -1;
}

export const TICK_BIN_PX = 3;

/**
 * Event counts per TICK_BIN_PX of lane, or null while single ticks are still readable (fewer than one event per
 * two bins on average). A crowded lane drawn as ticks is a solid bar that says nothing.
 */
export function tickHistogram(times: readonly number[], window: { t0: number; t1: number }, width: number): number[] | null {
  const bins = Math.max(1, Math.floor(width / TICK_BIN_PX));
  const span = window.t1 - window.t0;
  if (span <= 0) return null;
  const counts = new Array<number>(bins).fill(0);
  let total = 0;
  for (const t of times) {
    if (t < window.t0 || t > window.t1) continue;
    const bin = Math.min(bins - 1, Math.floor(((t - window.t0) / span) * bins));
    counts[bin] = (counts[bin] ?? 0) + 1;
    total += 1;
  }
  return total > bins / 2 ? counts : null;
}
