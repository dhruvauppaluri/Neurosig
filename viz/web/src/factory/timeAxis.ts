// Time <-> pixel mapping shared by every timeline canvas, plus the playhead interpolation used for drawing only.

export interface TimeWindow {
  t0: number;
  t1: number;
}

export const SPEED_STEPS: readonly number[] = [0.05, 0.1, 0.25, 1, 2];
export const WINDOW_CHOICES: readonly (number | null)[] = [null, 10, 2];

export function clamp(value: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, value));
}

/** Window of `lengthS` seconds centred on `centerS`, kept inside [0, durationS]. `null` means the whole session. */
export function windowFor(durationS: number, lengthS: number | null, centerS: number): TimeWindow {
  if (lengthS === null || lengthS >= durationS) return { t0: 0, t1: durationS };
  const t0 = clamp(centerS - lengthS / 2, 0, durationS - lengthS);
  return { t0, t1: t0 + lengthS };
}

export function timeToX(t: number, window: TimeWindow, widthPx: number): number {
  const span = window.t1 - window.t0;
  if (span <= 0) return 0;
  return ((t - window.t0) / span) * widthPx;
}

export function xToTime(x: number, window: TimeWindow, widthPx: number): number {
  if (widthPx <= 0) return window.t0;
  return window.t0 + (x / widthPx) * (window.t1 - window.t0);
}

export function clampToSession(t: number, durationS: number): number {
  return clamp(t, 0, Math.max(0, durationS));
}

/**
 * Where to draw the playhead between frames: extrapolate from the last frame's clock using the wall time
 * since it arrived. Drawing only; displayed numbers always come from the server's values.
 */
export function interpolatePlayhead(
  anchorT: number,
  anchorWallMs: number,
  nowWallMs: number,
  speed: number,
  playing: boolean,
  capT: number,
): number {
  if (!playing) return Math.min(anchorT, capT);
  const elapsedS = Math.max(0, nowWallMs - anchorWallMs) / 1000;
  return Math.min(anchorT + elapsedS * speed, capT);
}

export function formatSeconds(t: number): string {
  return `${t.toFixed(3)} s`;
}

export function speedLabel(speed: number): string {
  return `${speed}x`;
}
