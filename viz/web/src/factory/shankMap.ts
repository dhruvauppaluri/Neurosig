// Pure geometry for the 2-D shank map: which events are drawn, axis scales and hit testing.
import type { Manifest, RasterPayload, Vec3, EventDetail } from "./types.ts";
import type { LayerVisibility } from "./visibility.ts";

export const MAP_WINDOW_S = 0.1;
export const MAP_MAX_EVENTS = 200;
export const LATERAL_HALF_UM = 90;
export const AXIAL_PAD_UM = 30;
export const NEAR_SPAN_UM = 400;
const HIT_PX = 8;

export interface MapView {
  yLo: number;
  yHi: number;
}

export interface MapEvent {
  kind: "tp" | "fp" | "missed";
  /** Detection index, or spike index for a missed spike. */
  id: number;
  neuron: number;
  site: [number, number] | null;
  estimate: [number, number] | null;
}

export interface MapScale {
  x: (um: number) => number;
  y: (um: number) => number;
}

/** Axial range: every site, or a span around `centre` when the shank is long and `near` is on. */
export function mapView(manifest: Manifest, near: boolean, centre: number | null): MapView {
  let lo = Infinity;
  let hi = -Infinity;
  for (const site of manifest.probe.sites) {
    lo = Math.min(lo, site.xyz_um[1]);
    hi = Math.max(hi, site.xyz_um[1]);
  }
  if (!Number.isFinite(lo)) return { yLo: 0, yHi: 1 };
  if (near && centre !== null && hi - lo > NEAR_SPAN_UM) {
    const mid = Math.min(Math.max(centre, lo + NEAR_SPAN_UM / 2), hi - NEAR_SPAN_UM / 2);
    return { yLo: mid - NEAR_SPAN_UM / 2, yHi: mid + NEAR_SPAN_UM / 2 };
  }
  return { yLo: lo - AXIAL_PAD_UM, yHi: hi + AXIAL_PAD_UM };
}

export function mapScale(view: MapView, box: { left: number; top: number; width: number; height: number }): MapScale {
  return {
    x: (um) => box.left + ((um + LATERAL_HALF_UM) / (2 * LATERAL_HALF_UM)) * box.width,
    y: (um) => box.top + (1 - (um - view.yLo) / (view.yHi - view.yLo)) * box.height,
  };
}

const flat = (p: Vec3 | null | undefined): [number, number] | null => (p ? [p[0], p[1]] : null);

/** Events in (playhead - window, playhead], newest last, capped at MAP_MAX_EVENTS. */
export function recentEvents(
  manifest: Manifest,
  raster: RasterPayload | null,
  playhead: number,
  layers: LayerVisibility,
): MapEvent[] {
  if (!raster) return [];
  const out: (MapEvent & { t: number })[] = [];
  const inside = (t: number): boolean => t <= playhead + 1e-9 && t > playhead - MAP_WINDOW_S;
  if (layers.detections) {
    raster.detections.t.forEach((t, i) => {
      if (!inside(t)) return;
      const site = manifest.probe.sites[raster.detections.ch[i] ?? -1];
      out.push({
        t,
        kind: raster.detections.cls[i] ?? "fp",
        id: raster.detections.k[i] ?? -1,
        neuron: raster.detections.n?.[i] ?? -1,
        site: flat(site?.xyz_um),
        estimate: layers.estimates ? flat(raster.detections.est_um?.[i]) : null,
      });
    });
  }
  if (layers.missedSpikes) {
    raster.missed.t.forEach((t, i) => {
      if (inside(t)) out.push({ t, kind: "missed", id: raster.missed.s[i] ?? -1, neuron: raster.missed.n[i] ?? -1, site: null, estimate: null });
    });
  }
  return out.sort((a, b) => a.t - b.t).slice(-MAP_MAX_EVENTS);
}

/** Neurons that fired in the window, for the flash. */
export function recentlyFired(raster: RasterPayload | null, playhead: number): Set<number> {
  const fired = new Set<number>();
  raster?.spikes.t.forEach((t, i) => {
    if (t <= playhead + 1e-9 && t > playhead - MAP_WINDOW_S) fired.add(raster.spikes.n[i] ?? -1);
  });
  return fired;
}

export interface HitTarget {
  x: number;
  y: number;
  kind: "neuron" | "detection" | "missed";
  id: number;
}

/** Closest target within HIT_PX. Later targets win ties, so what is drawn on top is what is picked. */
export function pickTarget(targets: readonly HitTarget[], x: number, y: number): HitTarget | null {
  let best: HitTarget | null = null;
  let distance = HIT_PX;
  for (const target of targets) {
    const d = Math.hypot(target.x - x, target.y - y);
    if (d <= distance) {
      best = target;
      distance = d;
    }
  }
  return best;
}

/** Positions of the selected event for the highlight. Truth is withheld when the mode hides it. */
export function selectedPositions(
  detail: EventDetail | null,
  layers: LayerVisibility,
): { truth: [number, number] | null; estimate: [number, number] | null; channel: number } | null {
  if (!detail) return null;
  return {
    truth: layers.truthMarkers ? flat(detail.truth_xyz_um) : null,
    estimate: layers.estimates ? flat(detail.estimate_xyz_um) : null,
    channel: detail.peak_channel,
  };
}
