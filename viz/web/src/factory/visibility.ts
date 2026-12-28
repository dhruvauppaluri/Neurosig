// Which layers each view mode draws. "Truth" shows only what was generated, "Detector sees" only what the trace offers.
import type { ViewMode } from "./types.ts";

export interface LayerVisibility {
  neurons: boolean;
  truthSpikes: boolean;
  missedSpikes: boolean;
  /** Raster rows grouped by region. When false the raster shows detections only, in one lane. */
  regionRaster: boolean;
  errors: boolean;
  detections: boolean;
  estimates: boolean;
  truthMarkers: boolean;
  /** Whether true and false positives may be told apart. The detector cannot know that. */
  outcomes: boolean;
  /** Population rates, latent factors and drift are simulator truth. */
  truthLanes: boolean;
}

export function layerVisibility(mode: ViewMode): LayerVisibility {
  if (mode === "detector") {
    return {
      neurons: false,
      truthSpikes: false,
      missedSpikes: false,
      regionRaster: false,
      errors: false,
      detections: true,
      estimates: true,
      truthMarkers: false,
      outcomes: false,
      truthLanes: false,
    };
  }
  if (mode === "truth") {
    return {
      neurons: true,
      truthSpikes: true,
      missedSpikes: false,
      regionRaster: true,
      errors: false,
      detections: false,
      estimates: false,
      truthMarkers: true,
      outcomes: false,
      truthLanes: true,
    };
  }
  return {
    neurons: true,
    truthSpikes: true,
    missedSpikes: true,
    regionRaster: true,
    errors: true,
    detections: true,
    estimates: true,
    truthMarkers: true,
    outcomes: true,
    truthLanes: true,
  };
}

/** Region isolation (click a region) hides every other region's neurons. `null` means no isolation. */
export function regionIsVisible(region: string, isolatedRegion: string | null): boolean {
  return isolatedRegion === null || region === isolatedRegion;
}

export function neuronIsVisible(mode: ViewMode, region: string, isolatedRegion: string | null): boolean {
  return layerVisibility(mode).neurons && regionIsVisible(region, isolatedRegion);
}

export const ROOT_NAME = "root";
export const ROOT_OPACITY = 0.3;
export const CROSSED_OPACITY = 0.36;
export const ISOLATED_OPACITY = 0.5;
export const FAINT_OPACITY = 0.04;

export interface ModelStyleInput {
  region: string;
  /** The probe passes through this region. */
  crossed: boolean;
  isolated: string | null;
  showOthers: boolean;
  tintByRate: boolean;
  /** Population rate of this region (Hz, last rate window), or null when unknown. */
  rateHz: number | null;
  /** Largest population rate across regions in the current window. */
  maxRateHz: number;
}

export interface ModelStyle {
  visible: boolean;
  opacity: number;
}

/**
 * Anatomy mesh style. Crossed regions are translucent; others are hidden or faint. Isolation shows one region.
 * Tint follows population rate only when `tintByRate` is on; the UI labels that tint explicitly.
 */
export function modelRegionStyle(input: ModelStyleInput): ModelStyle {
  if (input.isolated !== null) {
    return input.region === input.isolated
      ? { visible: true, opacity: ISOLATED_OPACITY }
      : { visible: false, opacity: 0 };
  }
  if (input.crossed) {
    if (input.tintByRate && input.rateHz !== null && input.maxRateHz > 0) {
      const share = Math.min(1, Math.max(0, input.rateHz / input.maxRateHz));
      return { visible: true, opacity: 0.1 + 0.4 * share };
    }
    return { visible: true, opacity: CROSSED_OPACITY };
  }
  return input.showOthers ? { visible: true, opacity: FAINT_OPACITY } : { visible: false, opacity: 0 };
}

/** The first name, walking up from the hit object, that is a known region. `names` is ordered nearest first. */
export function resolveRegion(names: readonly string[], known: ReadonlySet<string>): string | null {
  for (const name of names) {
    if (known.has(name)) return name;
  }
  return null;
}
