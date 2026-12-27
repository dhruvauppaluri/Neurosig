// Pure reducer for streamed frames. The log is mutable on purpose: the 3D scene and the canvases read it every
// animation frame, and it never becomes React state.
import { RingBuffer } from "./ringBuffer.ts";
import { interpolatePlayhead } from "./timeAxis.ts";
import type { FrameMessage, RasterPayload, Vec3 } from "./types.ts";

export const FLASH_CAPACITY = 600;
export const DETECTION_CAPACITY = 400;
export const MISSED_CAPACITY = 400;
export const LATE_TOLERANCE_MS = 200;
/** Per-frame decay of the rate window. 0.97 is about one second at 30 frames per second. */
const RATE_DECAY = 0.97;

export interface SpikeSample {
  t: number;
  n: number;
  /** Spike index from the frame; -1 when the sample came from a raster response. */
  i: number;
}

export interface DetectionSample {
  t: number;
  ch: number;
  cls: "tp" | "fp";
  n: number;
  /** Detection index; -1 when unknown (raster response without indices). */
  k: number;
  est: Vec3 | null;
}

export interface MissedSample {
  t: number;
  n: number;
  s: number;
}

export interface FrameLog {
  spikes: RingBuffer<SpikeSample>;
  detections: RingBuffer<DetectionSample>;
  missed: RingBuffer<MissedSample>;
  playhead: number;
  processedUntil: number;
  playing: boolean;
  speed: number;
  /** Wall-clock arrival time (ms) of the frame that set `playhead`. */
  anchorWallMs: number | null;
  lastSeq: number | null;
  expectedT0: number | null;
  lastArrivalMs: number | null;
  seqGaps: number;
  simGaps: number;
  lateFrames: number;
  framesApplied: number;
  spikesTotal: number;
  spikesDropped: number;
  measuredRate: number | null;
  /** Decaying sums of simulated seconds and wall milliseconds while playing. Their ratio is the measured rate. */
  rateSimAcc: number;
  rateWallAcc: number;
  regionRates: Record<string, number>;
  rateWindowS: number;
  latent: Record<string, number>;
  behavior: Record<string, number>;
  driftUm: number;
}

export function createFrameLog(): FrameLog {
  return {
    spikes: new RingBuffer<SpikeSample>(FLASH_CAPACITY),
    detections: new RingBuffer<DetectionSample>(DETECTION_CAPACITY),
    missed: new RingBuffer<MissedSample>(MISSED_CAPACITY),
    playhead: 0,
    processedUntil: 0,
    playing: false,
    speed: 1,
    anchorWallMs: null,
    lastSeq: null,
    expectedT0: null,
    lastArrivalMs: null,
    seqGaps: 0,
    simGaps: 0,
    lateFrames: 0,
    framesApplied: 0,
    spikesTotal: 0,
    spikesDropped: 0,
    measuredRate: null,
    rateSimAcc: 0,
    rateWallAcc: 0,
    regionRates: {},
    rateWindowS: 0,
    latent: {},
    behavior: {},
    driftUm: 0,
  };
}

/** A frame is late when the wall-clock gap since the previous frame exceeds its expected duration by the tolerance. */
export function isLateFrame(gapMs: number, simSpanS: number, speed: number, playing: boolean): boolean {
  if (!playing || speed <= 0) return false;
  const expectedMs = (simSpanS / speed) * 1000;
  return gapMs > expectedMs + LATE_TOLERANCE_MS;
}

/** Moves the clock (play, pause, speed) without touching the live samples. */
export function moveClock(log: FrameLog, t: number, playing: boolean, speed: number, nowWallMs: number): void {
  log.playhead = t;
  log.playing = playing;
  log.speed = speed;
  log.anchorWallMs = nowWallMs;
  log.expectedT0 = null;
  log.lastArrivalMs = null;
  log.measuredRate = null;
  log.rateSimAcc = 0;
  log.rateWallAcc = 0;
}

/** Hello and seek: moves the clock and clears the live samples, which belong to the old position. */
export function resetClock(log: FrameLog, t: number, playing: boolean, speed: number, nowWallMs: number): void {
  moveClock(log, t, playing, speed, nowWallMs);
  log.spikes.clear();
  log.detections.clear();
  log.missed.clear();
}

export interface FrameReport {
  seqGap: boolean;
  simGap: boolean;
  late: boolean;
}

/** Folds one frame into the log. `arrivalWallMs` is the client clock when the frame arrived. */
export function applyFrame(log: FrameLog, frame: FrameMessage, arrivalWallMs: number): FrameReport {
  const report: FrameReport = { seqGap: false, simGap: false, late: false };
  if (log.lastSeq !== null && frame.seq !== log.lastSeq + 1) {
    report.seqGap = true;
    log.seqGaps += 1;
  }
  log.lastSeq = frame.seq;

  if (log.expectedT0 !== null && Math.abs(frame.t0 - log.expectedT0) > 1e-9) {
    report.simGap = true;
    log.simGaps += 1;
  }

  const simSpanS = frame.t1 - frame.t0;
  if (log.lastArrivalMs !== null) {
    const gapMs = arrivalWallMs - log.lastArrivalMs;
    if (isLateFrame(gapMs, simSpanS, frame.speed, frame.playing)) {
      report.late = true;
      log.lateFrames += 1;
    }
    // Windowed ratio, not a per-frame ratio: a burst of frames after a stall has tiny wall gaps but real spans.
    if (frame.playing && gapMs >= 0 && simSpanS > 0) {
      log.rateSimAcc = log.rateSimAcc * RATE_DECAY + simSpanS;
      log.rateWallAcc = log.rateWallAcc * RATE_DECAY + gapMs;
      log.measuredRate = log.rateWallAcc > 0 ? log.rateSimAcc / (log.rateWallAcc / 1000) : null;
    }
  }

  const { spikes, detections, missed } = frame;
  spikes.t.forEach((t, index) => log.spikes.push({ t, n: spikes.n[index] ?? -1, i: spikes.i[index] ?? -1 }));
  detections.t.forEach((t, index) =>
    log.detections.push({
      t,
      ch: detections.ch[index] ?? -1,
      cls: detections.cls[index] ?? "fp",
      n: detections.n[index] ?? -1,
      k: detections.k[index] ?? -1,
      est: detections.est_mm[index] ?? null,
    }),
  );
  missed.t.forEach((t, index) => log.missed.push({ t, n: missed.n[index] ?? -1, s: missed.s[index] ?? -1 }));

  log.framesApplied += 1;
  log.spikesTotal = frame.spikes_total;
  log.spikesDropped += frame.spikes_dropped;
  log.regionRates = frame.region_rates_hz;
  log.rateWindowS = frame.rate_window_s;
  log.latent = frame.latent;
  log.behavior = frame.behavior;
  log.driftUm = frame.drift_um;
  log.processedUntil = frame.processed_until_s;
  log.playing = frame.playing;
  log.speed = frame.speed;
  log.playhead = frame.t1;
  log.anchorWallMs = arrivalWallMs;
  log.expectedT0 = frame.t1;
  log.lastArrivalMs = arrivalWallMs;
  return report;
}

/**
 * Replaces the live samples inside [t0, t1] with a raster response. Used after a seek while paused, when no
 * frames arrive, so the scene and lanes show recent activity. Indices come from the raster, so selection works.
 */
export function ingestRaster(log: FrameLog, raster: RasterPayload, t0: number, t1: number): void {
  const inWindow = (t: number): boolean => t >= t0 && t <= t1;
  log.spikes.retain((sample) => !inWindow(sample.t));
  log.detections.retain((sample) => !inWindow(sample.t));
  log.missed.retain((sample) => !inWindow(sample.t));
  raster.spikes.t.forEach((t, index) => log.spikes.push({ t, n: raster.spikes.n[index] ?? -1, i: -1 }));
  raster.detections.t.forEach((t, index) =>
    log.detections.push({
      t,
      ch: raster.detections.ch[index] ?? -1,
      cls: raster.detections.cls[index] ?? "fp",
      n: -1,
      k: raster.detections.k[index] ?? -1,
      est: null,
    }),
  );
  raster.missed.t.forEach((t, index) =>
    log.missed.push({ t, n: raster.missed.n[index] ?? -1, s: raster.missed.s[index] ?? -1 }),
  );
}

/** Visual playhead for drawing. Never written back to any displayed value. */
export function drawnPlayhead(log: FrameLog, nowWallMs: number): number {
  if (log.anchorWallMs === null) return log.playhead;
  return interpolatePlayhead(log.playhead, log.anchorWallMs, nowWallMs, log.speed, log.playing, log.processedUntil);
}
