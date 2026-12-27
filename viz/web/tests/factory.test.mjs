import assert from "node:assert/strict";
import { test } from "node:test";
import { RingBuffer } from "../src/factory/ringBuffer.ts";
import {
  DETECTION_CAPACITY,
  FLASH_CAPACITY,
  applyFrame,
  createFrameLog,
  drawnPlayhead,
  ingestRaster,
  isLateFrame,
  moveClock,
  resetClock,
} from "../src/factory/frameLog.ts";
import {
  LATERAL_EXAGGERATION,
  cameraPreset,
  decomposeAlongShank,
  extendedShank,
  dot,
  probeAxis,
  toViewerPoint,
} from "../src/factory/viewer.ts";
import { mapScale, mapView, pickTarget, recentEvents, recentlyFired } from "../src/factory/shankMap.ts";
import { layerVisibility, neuronIsVisible, regionIsVisible } from "../src/factory/visibility.ts";
import {
  clampToSession,
  interpolatePlayhead,
  timeToX,
  windowFor,
  xToTime,
} from "../src/factory/timeAxis.ts";
import { backoffDelayMs, streamUrl } from "../src/factory/client.ts";
import { evidenceSummary, fmtCount, fmtNumber, fmtPercent, priorsBadgeText, priorsStatusKind, distance } from "../src/factory/format.ts";

function frame(overrides = {}) {
  return {
    type: "frame",
    v: 1,
    seq: 1,
    t0: 0,
    t1: 0.1,
    wall_ms: 0,
    spikes: { i: [], n: [], t: [] },
    detections: { k: [], t: [], ch: [], cls: [], n: [], est_mm: [] },
    missed: { s: [], n: [], t: [] },
    spikes_total: 0,
    spikes_dropped: 0,
    region_rates_hz: {},
    rate_window_s: 0.5,
    latent: {},
    behavior: {},
    drift_um: 0,
    processed_until_s: 10,
    playing: true,
    speed: 1,
    ...overrides,
  };
}

test("ring buffer keeps only the newest items and never grows past capacity", () => {
  const ring = new RingBuffer(3);
  for (let i = 0; i < 10; i += 1) ring.push(i);
  assert.equal(ring.size, 3);
  assert.deepEqual(ring.toArray(), [7, 8, 9]);
  assert.equal(ring.latest(), 9);
  assert.throws(() => ring.at(3), RangeError);
  assert.throws(() => new RingBuffer(0), RangeError);
  assert.throws(() => new RingBuffer(2.5), RangeError);
});

test("ring buffer retain and clear keep order and reset bounds", () => {
  const ring = new RingBuffer(4);
  [1, 2, 3, 4, 5, 6].forEach((x) => ring.push(x));
  ring.retain((x) => x % 2 === 0);
  assert.deepEqual(ring.toArray(), [4, 6]);
  ring.clear();
  assert.equal(ring.size, 0);
  assert.equal(ring.latest(), undefined);
  ring.push(9);
  assert.deepEqual(ring.toArray(), [9]);
});

test("flash and detection logs are capped and recycle the oldest", () => {
  const log = createFrameLog();
  const spikeT = Array.from({ length: FLASH_CAPACITY + 25 }, (_, i) => i * 0.001);
  applyFrame(
    log,
    frame({ t1: 1, spikes: { i: spikeT.map((_, i) => i), n: spikeT.map(() => 3), t: spikeT } }),
    100,
  );
  assert.equal(log.spikes.size, FLASH_CAPACITY);
  assert.equal(log.spikes.at(0).t, 25 * 0.001);
  assert.equal(log.spikes.latest().i, FLASH_CAPACITY + 24);
  assert.ok(DETECTION_CAPACITY > 0);
});

test("sequence and simulated-time gaps are counted, contiguous frames are not", () => {
  const log = createFrameLog();
  const first = applyFrame(log, frame({ seq: 1, t0: 0, t1: 0.1 }), 0);
  assert.deepEqual(first, { seqGap: false, simGap: false, late: false });
  const second = applyFrame(log, frame({ seq: 2, t0: 0.1, t1: 0.2 }), 33);
  assert.equal(second.seqGap, false);
  assert.equal(second.simGap, false);
  const skipped = applyFrame(log, frame({ seq: 5, t0: 0.5, t1: 0.6 }), 66);
  assert.equal(skipped.seqGap, true);
  assert.equal(skipped.simGap, true);
  assert.equal(log.seqGaps, 1);
  assert.equal(log.simGaps, 1);
  assert.equal(log.playhead, 0.6);
  assert.equal(log.framesApplied, 3);
});

test("late frames are counted against the expected simulated duration at the current speed", () => {
  assert.equal(isLateFrame(100, 0.1, 1, true), false);
  assert.equal(isLateFrame(400, 0.1, 1, true), true);
  // 0.1 s of simulation at 0.1x takes 1000 ms of wall time, so a 900 ms gap is on schedule.
  assert.equal(isLateFrame(900, 0.1, 0.1, true), false);
  assert.equal(isLateFrame(5000, 0.1, 1, false), false, "paused streams are never late");

  const log = createFrameLog();
  applyFrame(log, frame({ seq: 1, t0: 0, t1: 0.1 }), 0);
  const report = applyFrame(log, frame({ seq: 2, t0: 0.1, t1: 0.2 }), 500);
  assert.equal(report.late, true);
  assert.equal(log.lateFrames, 1);
});

test("measured playback rate follows simulated seconds per wall second", () => {
  const log = createFrameLog();
  applyFrame(log, frame({ seq: 1, t0: 0, t1: 0.1, speed: 1 }), 0);
  applyFrame(log, frame({ seq: 2, t0: 0.1, t1: 0.2, speed: 1 }), 100);
  assert.ok(Math.abs(log.measuredRate - 1) < 1e-9);
});

test("a seek clears live samples; play and pause keep them", () => {
  const log = createFrameLog();
  applyFrame(log, frame({ seq: 1, t0: 0, t1: 0.1, spikes: { i: [0], n: [4], t: [0.05] } }), 0);
  moveClock(log, 0.1, false, 1, 10);
  assert.equal(log.spikes.size, 1, "pause must not drop recent flashes");
  resetClock(log, 3, true, 1, 20);
  assert.equal(log.spikes.size, 0, "a seek drops samples from the old position");
  assert.equal(log.expectedT0, null);
});

test("raster ingestion replaces only the samples inside the requested window", () => {
  const log = createFrameLog();
  applyFrame(
    log,
    frame({
      seq: 1,
      t0: 0,
      t1: 1,
      spikes: { i: [0, 1], n: [1, 2], t: [0.2, 0.9] },
      detections: { k: [7], t: [0.25], ch: [3], cls: ["tp"], n: [1], est_mm: [[0, 0, 0]] },
    }),
    0,
  );
  const raster = {
    t0: 0.5,
    t1: 1,
    spikes: { t: [0.6, 0.95], n: [5, 6] },
    detections: { t: [0.7], ch: [4], cls: ["fp"], k: [11] },
    missed: { s: [42], n: [9], t: [0.8] },
    total_spikes: 2,
    shown_spikes: 2,
    missed_total: 1,
    detections_total: 1,
    detections_shown: 1,
  };
  ingestRaster(log, raster, 0.5, 1);
  const spikeTimes = log.spikes.toArray().map((s) => s.t);
  assert.deepEqual(spikeTimes, [0.2, 0.6, 0.95]);
  const detections = log.detections.toArray();
  assert.equal(detections.length, 2);
  assert.equal(detections[0].t, 0.25, "detection outside the window is kept");
  assert.equal(detections[1].cls, "fp");
  assert.equal(detections[1].k, 11, "raster detections carry their index, so selection works while paused");
  assert.equal(log.missed.latest().s, 42, "raster missed spikes are kept with their spike index");
});

test("drawn playhead extrapolates while playing and never passes processed time", () => {
  const log = createFrameLog();
  applyFrame(log, frame({ seq: 1, t0: 0, t1: 1, speed: 2, processed_until_s: 1.5 }), 1000);
  assert.equal(drawnPlayhead(log, 1000), 1);
  assert.ok(Math.abs(drawnPlayhead(log, 1250) - 1.5) < 1e-9);
  assert.equal(drawnPlayhead(log, 5000), 1.5, "clamped at processed_until_s");
  assert.equal(interpolatePlayhead(2, 0, 100, 1, false, 10), 2, "paused playhead does not move");
});

test("probe-frame exaggeration scales only the lateral offset and keeps position along the shank", () => {
  const axis = probeAxis([0, -3, 0], [0, 3, 0], [0, 1, 0]);
  const point = [0.05, 1.25, 0.02];
  const plain = toViewerPoint(point, axis, false);
  assert.deepEqual(plain, point);
  const exaggerated = toViewerPoint(point, axis, true);
  const before = decomposeAlongShank(point, axis);
  const after = decomposeAlongShank(exaggerated, axis);
  assert.ok(Math.abs(after.axialMm - before.axialMm) < 1e-12, "axial position is unchanged");
  for (let i = 0; i < 3; i += 1) {
    assert.ok(Math.abs(after.lateral[i] - LATERAL_EXAGGERATION * before.lateral[i]) < 1e-12);
  }
});

test("exaggeration uses the tilted probe axis, not the world y axis", () => {
  const up = [0.6, 0.8, 0];
  const axis = probeAxis([1, 1, 1], [1 + 6 * up[0], 1 + 6 * up[1], 1], up);
  const point = [1 + 2 * up[0] + 0.1, 1 + 2 * up[1] - 0.05, 1.2];
  const out = toViewerPoint(point, axis, true);
  const before = decomposeAlongShank(point, axis);
  const after = decomposeAlongShank(out, axis);
  assert.ok(Math.abs(after.axialMm - before.axialMm) < 1e-9);
  assert.ok(Math.abs(dot(after.lateral, axis.up)) < 1e-9, "lateral offset stays perpendicular to the shank");
  assert.ok(Math.abs(distance(after.lateral, [0, 0, 0]) - 20 * distance(before.lateral, [0, 0, 0])) < 1e-9);
});

test("shank camera preset looks at the shank midpoint from a perpendicular side", () => {
  const axis = probeAxis([0, 0, 0], [0, 3.8, 0], [0, 1, 0]);
  const shank = cameraPreset("shank", axis);
  assert.deepEqual(shank.target, [0, 1.9, 0]);
  const offset = [0, 1, 2].map((i) => shank.position[i] - shank.target[i]);
  assert.ok(Math.abs(dot(offset, axis.up)) < 1e-9, "camera sits level with the shank midpoint");
  assert.ok(Math.hypot(...offset) >= 2.5 - 1e-9);
  const whole = cameraPreset("whole", axis);
  assert.deepEqual(whole.target, [0, 0, 0]);
});

test("visibility: detector mode hides neurons, truth spikes, missed spikes and errors", () => {
  const detector = layerVisibility("detector");
  assert.equal(detector.neurons, false);
  assert.equal(detector.truthSpikes, false);
  assert.equal(detector.missedSpikes, false);
  assert.equal(detector.regionRaster, false, "raster must not group by neuron region");
  assert.equal(detector.errors, false);
  assert.equal(detector.truthMarkers, false);
  assert.equal(detector.detections, true);
  assert.equal(detector.estimates, true);
});

test("visibility: compare shows everything, truth shows only what was generated, isolation hides regions", () => {
  assert.ok(Object.values(layerVisibility("compare")).every((value) => value === true));
  const truth = layerVisibility("truth");
  assert.deepEqual([truth.neurons, truth.truthSpikes, truth.truthLanes], [true, true, true]);
  assert.deepEqual([truth.detections, truth.estimates, truth.errors, truth.missedSpikes], [false, false, false, false]);
  assert.equal(layerVisibility("detector").outcomes, false, "the detector cannot tell true from false positives");
  assert.equal(layerVisibility("detector").truthLanes, false);
  assert.equal(regionIsVisible("VISp", null), true);
  assert.equal(regionIsVisible("VISp", "VISp"), true);
  assert.equal(regionIsVisible("LGd", "VISp"), false);
  assert.equal(neuronIsVisible("detector", "VISp", null), false);
  assert.equal(neuronIsVisible("truth", "VISp", "LGd"), false);
  assert.equal(neuronIsVisible("compare", "LGd", "LGd"), true);
});

test("time to pixel and pixel to time are inverses over the window", () => {
  const window = { t0: 10, t1: 12 };
  assert.equal(timeToX(10, window, 400), 0);
  assert.equal(timeToX(12, window, 400), 400);
  assert.equal(timeToX(11, window, 400), 200);
  assert.equal(xToTime(100, window, 400), 10.5);
  for (const t of [10.1, 10.9, 11.999]) {
    assert.ok(Math.abs(xToTime(timeToX(t, window, 333), window, 333) - t) < 1e-12);
  }
  assert.equal(timeToX(11, { t0: 5, t1: 5 }, 400), 0, "zero span does not divide by zero");
  assert.equal(xToTime(10, window, 0), 10);
});

test("windows are clamped to the session and whole-session selection covers it", () => {
  assert.deepEqual(windowFor(60, null, 30), { t0: 0, t1: 60 });
  assert.deepEqual(windowFor(60, 10, 30), { t0: 25, t1: 35 });
  assert.deepEqual(windowFor(60, 10, 1), { t0: 0, t1: 10 });
  assert.deepEqual(windowFor(60, 10, 59), { t0: 50, t1: 60 });
  assert.deepEqual(windowFor(5, 10, 2), { t0: 0, t1: 5 });
  assert.equal(clampToSession(-1, 60), 0);
  assert.equal(clampToSession(61, 60), 60);
});

test("backoff doubles from 500 ms and caps at 8 s; stream URL keeps the page scheme and host", () => {
  assert.equal(backoffDelayMs(0), 500);
  assert.equal(backoffDelayMs(1), 1000);
  assert.equal(backoffDelayMs(2), 2000);
  assert.equal(backoffDelayMs(4), 8000);
  assert.equal(backoffDelayMs(50), 8000);
  assert.equal(
    streamUrl("abc", "https:", "example.test:8443"),
    "wss://example.test:8443/api/factory/v1/stream?session=abc",
  );
  assert.equal(streamUrl("a b", "http:", "127.0.0.1:5173"), "ws://127.0.0.1:5173/api/factory/v1/stream?session=a%20b");
});

test("formatting: priors badge text follows the status, missing values show a dash", () => {
  assert.equal(priorsStatusKind("placeholder_v1"), "placeholder");
  assert.equal(priorsBadgeText(priorsStatusKind("IBL calibrated 2026")), "IBL-calibrated priors");
  assert.equal(priorsBadgeText(priorsStatusKind("draft")), "Priors: unverified status");
  assert.equal(fmtNumber(null), "\u2014");
  assert.equal(fmtNumber(1.234, 2), "1.23");
  assert.equal(fmtPercent(0.5), "50.0%");
  assert.equal(fmtCount(1234.4), "1,234");
});

import {
  nearestWithin,
  rasterRows,
  regionBands,
  regionDepthOrder,
  isRecent,
  tickHistogram,
} from "../src/factory/lanes.ts";
import { FactoryStore, NOTIFY_INTERVAL_MS } from "../src/factory/store.ts";

test("region depth order is shallowest first and rows are grouped by region", () => {
  const segments = [
    { region: "CA1", y_lo_um: -200, y_hi_um: 600 },
    { region: "VISp", y_lo_um: 1800, y_hi_um: 3400 },
    { region: "LGd", y_lo_um: 600, y_hi_um: 1800 },
  ];
  const order = regionDepthOrder(segments);
  assert.deepEqual(order, ["VISp", "LGd", "CA1"]);
  const neurons = [
    { id: 4, region: "CA1" },
    { id: 0, region: "VISp" },
    { id: 2, region: "LGd" },
    { id: 1, region: "VISp" },
    { id: 9, region: "unknown" },
  ];
  const rows = rasterRows(neurons, order);
  assert.equal(rows.get(0), 0);
  assert.equal(rows.get(1), 1);
  assert.equal(rows.get(2), 2);
  assert.equal(rows.get(4), 3);
  assert.equal(rows.get(9), 4, "unknown regions go last");
  const bands = regionBands(neurons, order, 100);
  assert.deepEqual(
    bands.map((b) => b.region),
    ["VISp", "LGd", "CA1"],
  );
  assert.ok(Math.abs(bands.reduce((sum, b) => sum + b.height, 0) - 80) < 1e-9, "unknown region has no band");
});

test("nearest lookup is exact on sorted arrays and respects tolerance", () => {
  const xs = [1, 4, 4.5, 10];
  assert.equal(nearestWithin(xs, 4.1, 1), 1);
  assert.equal(nearestWithin(xs, 4.4, 1), 2);
  assert.equal(nearestWithin(xs, 7, 2), -1);
  assert.equal(nearestWithin(xs, 10, 0), 3);
  assert.equal(nearestWithin([], 3, 5), -1);
  assert.equal(isRecent(5, 5.5, 1), true);
  assert.equal(isRecent(5.5, 5, 1), false, "future items are not recent");
});

test("store coalesces non-immediate patches and notifies immediately when asked", async () => {
  const store = new FactoryStore();
  let calls = 0;
  store.subscribe(() => {
    calls += 1;
  });
  store.patch({ seed: 1 });
  store.patch({ seed: 2 });
  store.patch({ seed: 3 });
  assert.equal(calls, 0, "no notification inside the throttle window");
  assert.equal(store.getState().seed, 3, "state is current even before notification");
  await new Promise((resolve) => setTimeout(resolve, NOTIFY_INTERVAL_MS + 50));
  assert.equal(calls, 1);
  store.patch({ seed: 4 }, true);
  assert.equal(calls, 2);
  store.dispose();
});

import {
  CROSSED_OPACITY,
  FAINT_OPACITY,
  ROOT_OPACITY,
  modelRegionStyle,
  resolveRegion,
} from "../src/factory/visibility.ts";

test("anatomy styling: crossed regions are translucent, others hidden or faint, isolation shows one region", () => {
  const base = { region: "VISp", crossed: true, isolated: null, showOthers: false, tintByRate: false, rateHz: null, maxRateHz: 0 };
  assert.deepEqual(modelRegionStyle(base), { visible: true, opacity: CROSSED_OPACITY });
  assert.deepEqual(modelRegionStyle({ ...base, crossed: false }), { visible: false, opacity: 0 });
  assert.deepEqual(modelRegionStyle({ ...base, crossed: false, showOthers: true }), { visible: true, opacity: FAINT_OPACITY });
  assert.deepEqual(modelRegionStyle({ ...base, isolated: "VISp", crossed: false }).visible, true);
  assert.deepEqual(modelRegionStyle({ ...base, isolated: "LGd" }), { visible: false, opacity: 0 });
  assert.ok(ROOT_OPACITY >= 0.1 && ROOT_OPACITY < 0.4, "root outline is visible but still translucent");
});

test("population tint is proportional to rate, bounded, and only used when enabled", () => {
  const base = { region: "VISp", crossed: true, isolated: null, showOthers: false, tintByRate: true, rateHz: 5, maxRateHz: 10 };
  const half = modelRegionStyle(base).opacity;
  const full = modelRegionStyle({ ...base, rateHz: 10 }).opacity;
  const none = modelRegionStyle({ ...base, rateHz: 0 }).opacity;
  assert.ok(none < half && half < full);
  assert.ok(Math.abs(full - 0.5) < 1e-12);
  assert.equal(modelRegionStyle({ ...base, tintByRate: false, rateHz: 10 }).opacity, CROSSED_OPACITY);
  assert.equal(modelRegionStyle({ ...base, rateHz: null }).opacity, CROSSED_OPACITY, "unknown rate falls back to the static tint");
});

test("region resolution walks from the nearest name and ignores unknown names", () => {
  const known = new Set(["VISp", "LGd"]);
  assert.equal(resolveRegion(["layer2", "VISp", "root"], known), "VISp");
  assert.equal(resolveRegion(["root"], known), null);
  assert.equal(resolveRegion([], known), null);
});

test("measured rate is a windowed ratio that a burst after a stall cannot inflate", () => {
  const log = createFrameLog();
  let wall = 0;
  let seq = 0;
  let t = 0;
  // Steady 1x playback: 0.1 s of simulation every 100 ms of wall time, for two seconds.
  for (let i = 0; i < 20; i += 1) {
    wall += 100;
    seq += 1;
    applyFrame(log, frame({ seq, t0: t, t1: t + 0.1, speed: 1, playing: true }), wall);
    t += 0.1;
  }
  assert.ok(Math.abs(log.measuredRate - 1) < 0.02, `steady rate ${log.measuredRate}`);
  // A burst: five frames arrive in 1 ms total, each covering 0.1 s of simulation.
  for (let i = 0; i < 5; i += 1) {
    wall += 0.2;
    seq += 1;
    applyFrame(log, frame({ seq, t0: t, t1: t + 0.1, speed: 1, playing: true }), wall);
    t += 0.1;
  }
  assert.ok(log.measuredRate < 3, `burst must not report ${log.measuredRate}`);
});

test("evidence summaries count labels for both the object and the string form", () => {
  assert.equal(evidenceSummary({ rates: "measured", amplitudes: "measured", noise: "placeholder" }), "2 measured, 1 placeholder");
  assert.equal(evidenceSummary("hand set"), "hand set");
  assert.equal(evidenceSummary(undefined), "");
});

test("extended shank runs past both recorded ends along the probe axis", () => {
  const axis = probeAxis([0, 0, 0], [0, 2, 0], [0, 1, 0]);
  const { from, to } = extendedShank(axis, 1.5, 0.5);
  assert.deepEqual(from, [0, -0.5, 0]);
  assert.deepEqual(to, [0, 3.5, 0]);
});

test("shank map: recent events respect the window, the cap and the view mode", () => {
  const sites = [0, 1, 2].map((i) => ({ ch: i, xyz_um: [i * 10, i * 20, 0], pos_mm: [0, 0, 0], region: "A", status: "good" }));
  const manifest = { probe: { sites }, neurons: { id: [5], xyz_um: [[1, 2, 3]] } };
  const raster = {
    t0: 0, t1: 2,
    spikes: { t: [0.5, 1.0], n: [5, 5] },
    detections: { t: [0.2, 0.93, 1.0, 1.1], ch: [0, 1, 2, 0], cls: ["tp", "tp", "fp", "tp"], k: [0, 1, 2, 3], n: [5, 5, -1, 5], est_um: [null, [1, 2, 3], null, null] },
    missed: { s: [7], n: [5], t: [0.95] },
  };
  const compare = recentEvents(manifest, raster, 1.0, layerVisibility("compare"));
  assert.deepEqual(compare.map((e) => [e.kind, e.id]), [["tp", 1], ["missed", 7], ["fp", 2]]);
  assert.deepEqual(compare[0].estimate, [1, 2]);
  assert.deepEqual(recentEvents(manifest, raster, 1.0, layerVisibility("truth")), []);
  assert.deepEqual(recentEvents(manifest, raster, 1.0, layerVisibility("detector")).map((e) => e.id), [1, 2]);
  assert.deepEqual([...recentlyFired(raster, 1.0)], [5]);
});

test("shank map: zoom stays inside the shank and picking takes the nearest target", () => {
  const sites = Array.from({ length: 101 }, (_, i) => ({ xyz_um: [0, i * 20, 0] }));
  const manifest = { probe: { sites } };
  assert.deepEqual(mapView(manifest, false, null), { yLo: -30, yHi: 2030 });
  assert.deepEqual(mapView(manifest, true, 10), { yLo: 0, yHi: 400 });
  const scale = mapScale({ yLo: 0, yHi: 400 }, { left: 0, top: 0, width: 180, height: 400 });
  assert.equal(scale.x(0), 90);
  assert.equal(scale.y(400), 0);
  const targets = [{ x: 0, y: 0, kind: "neuron", id: 1 }, { x: 5, y: 0, kind: "detection", id: 2 }];
  assert.equal(pickTarget(targets, 4, 0).id, 2);
  assert.equal(pickTarget(targets, 50, 50), null);
});

test("crowded tick lanes become a histogram that keeps every event", () => {
  const window = { t0: 0, t1: 10 };
  assert.equal(tickHistogram([1, 2, 3], window, 300), null);
  const times = Array.from({ length: 500 }, (_, i) => i / 50);
  const counts = tickHistogram([...times, 12], window, 300);
  assert.equal(counts.length, 100);
  assert.equal(counts.reduce((a, b) => a + b, 0), 500);
});
