// Mock of /api/factory/v1 for visual checks before the Python backend exists. Node builtins only.
// Serves deterministic synthetic data. Run: node tests/mock-factory-server.mjs [port]
import { createHash } from "node:crypto";
import { createServer } from "node:http";

const PORT = Number(process.argv[2] ?? 8765);
const BASE = "/api/factory/v1";
const DURATION_S = 30;
const PROCESS_RATE = 6; // simulated seconds processed per wall second after sampling
const SAMPLING_MS = 700;
const REGIONS = [
  { name: "VISp", color: "#6DCE9E", y_lo_um: 1800, y_hi_um: 3400 },
  { name: "LGd", color: "#0EC2A8", y_lo_um: 600, y_hi_um: 1800 },
  { name: "CA1", color: "#F0B36A", y_lo_um: -200, y_hi_um: 600 },
];
const TIP = [1.2, -0.2, 1.0];
const TOP = [1.2, 3.4, 1.0];
const UP = [0, 1, 0];

let seedState = 12345;
function rand() {
  seedState = (seedState * 1103515245 + 12345) & 0x7fffffff;
  return seedState / 0x7fffffff;
}
function gauss() {
  return Math.sqrt(-2 * Math.log(rand() + 1e-12)) * Math.cos(2 * Math.PI * rand());
}

const NEURONS = Array.from({ length: 70 }, (_, id) => {
  const y = 0.1 + rand() * 3.2;
  const depthUm = (y - TIP[1]) * 1000;
  const region = REGIONS.find((r) => y * 1000 - 0 >= r.y_lo_um / 1000 * 1000 && y * 1000 <= r.y_hi_um + 2000)
    ?? REGIONS[0];
  const pos = [TIP[0] + 0.04 * gauss(), y, TIP[2] + 0.04 * gauss()];
  return {
    id,
    region: id % 3 === 0 ? "LGd" : id % 3 === 1 ? "VISp" : "CA1",
    cls: id % 2 === 0 ? "exc" : "inh",
    xyz_um: [pos[0] * 1000, depthUm, pos[2] * 1000],
    pos_mm: pos,
    base_rate_hz: 3 + rand() * 12,
    amplitude_uv: 80 + rand() * 200,
    snr: 4 + rand() * 8,
  };
});

const SESSIONS = new Map();

function makeSession(id, controls) {
  const duration = controls.duration_s ?? DURATION_S;
  const spikes = [];
  for (const neuron of NEURONS) {
    let t = rand() * 0.5;
    while (t < duration) {
      spikes.push({ t, n: neuron.id });
      t += -Math.log(rand() + 1e-12) / neuron.base_rate_hz;
    }
  }
  spikes.sort((a, b) => a.t - b.t);
  spikes.forEach((s, i) => (s.i = i));
  const detections = [];
  const missed = [];
  for (const s of spikes) {
    const neuron = NEURONS[s.n];
    if (rand() < 0.78) {
      const est = [neuron.pos_mm[0] + 0.02 * gauss(), neuron.pos_mm[1] + 0.02 * gauss(), neuron.pos_mm[2] + 0.02 * gauss()];
      detections.push({ t: s.t, ch: Math.max(0, Math.min(31, Math.round((neuron.pos_mm[1] - TIP[1]) * 1000 / 15.5))), cls: "tp", n: s.n, est_mm: est, truth: neuron.pos_mm, s: s.i });
    } else {
      missed.push({ t: s.t, n: s.n, s: s.i });
    }
  }
  for (let k = 0; k < 40; k += 1) {
    const t = rand() * duration;
    const ch = Math.floor(rand() * 32);
    const pos = [TIP[0] + 0.03 * gauss(), TIP[1] + rand() * 3.2, TIP[2] + 0.03 * gauss()];
    detections.push({ t, ch, cls: "fp", n: -1, est_mm: pos, truth: null, s: -1 });
  }
  detections.sort((a, b) => a.t - b.t);
  detections.forEach((d, k) => (d.k = k));
  const session = {
    id,
    controls: { ...controls, duration_s: duration },
    duration,
    created: Date.now(),
    spikes,
    detections,
    missed,
    stream: null,
  };
  SESSIONS.set(id, session);
  return session;
}

function processedUntil(session) {
  const elapsedMs = Date.now() - session.created;
  if (elapsedMs < SAMPLING_MS) return 0;
  return Math.min(session.duration, ((elapsedMs - SAMPLING_MS) / 1000) * PROCESS_RATE);
}

function stateOf(session) {
  const processed = processedUntil(session);
  if (Date.now() - session.created < SAMPLING_MS) return "sampling";
  return processed >= session.duration ? "ready" : "processing";
}

const EVIDENCE_IBL = { rates: "measured", amplitudes: "measured", noise: "placeholder", background: "placeholder" };
const EVIDENCE_PLACEHOLDER = { rates: "placeholder", amplitudes: "placeholder", noise: "placeholder", background: "placeholder" };

function controlsDefaults() {
  return {
    seed: 7,
    duration_s: 10,
    priors: "placeholder",
    probe: "np1_32",
    trajectory: null,
    density_scale: 1,
    rate_scale: 1,
    amplitude_scale: 1,
    noise_scale: 1,
    hash_scale: 1,
    shared_gain: 1,
    movement_gain: 1,
    drift_um: null,
    drift_speed_um_per_s: 0,
    dead_fraction: null,
    behavior_mode: "ibl_wheel",
    decay_model: null,
    detector: "real_v2",
    localizer: "amplitude",
  };
}

function snippetFor(detection) {
  const channels = Array.from({ length: 11 }, (_, i) => Math.max(0, Math.min(31, detection.ch - 5 + i)));
  const uv = Array.from({ length: 60 }, (_, s) =>
    channels.map((ch, j) => {
      const center = 30;
      const amp = -180 * Math.exp(-((j - 5) ** 2) / 2) * Math.exp(-((s - center) ** 2) / 40);
      return Math.round((amp + 4 * gauss()) * 10) / 10;
    }),
  );
  return {
    fs: 30000,
    t0_ms: -1,
    channels,
    y_um: channels.map((ch) => ch * 15.5),
    uv,
    baseline_subtracted: true,
  };
}

function eventDetail(session, detection, index) {
  const neuron = detection.n >= 0 ? NEURONS[detection.n] : null;
  const truth = detection.truth ? detection.truth.map((v) => v * 1000) : null;
  const est = detection.est_mm.map((v) => v * 1000);
  const error = truth ? Math.hypot(...est.map((v, i) => v - truth[i])) : null;
  return {
    index,
    cls: detection.cls,
    t_s: detection.t,
    sample: Math.round(detection.t * 30000),
    peak_channel: detection.ch,
    score_sigma: 6 + rand() * 4,
    neuron_id: neuron ? neuron.id : null,
    region: neuron ? neuron.region : null,
    truth_xyz_um: truth,
    estimate_xyz_um: est,
    error_um: error,
    null_estimate_xyz_um: est.map((v) => v + 25),
    amplitude_uv: 120 + rand() * 60,
    snr: 6 + rand() * 4,
    snippet: snippetFor(detection),
    footprint_uv: Array.from({ length: 11 }, (_, i) => -Math.exp(-((i - 5) ** 2) / 3) * 150),
    reason: detection.cls === "tp"
      ? "Peak at site above 6 sigma; nearest neuron within 60 um of the estimate"
      : "No neuron within 60 um of the peak; classified as false positive",
  };
}

function regionRates(session, t1) {
  const window = 0.5;
  const rates = {};
  for (const r of REGIONS) rates[r.name] = 0;
  for (const s of session.spikes) {
    if (s.t > t1) break;
    if (s.t >= t1 - window) rates[NEURONS[s.n].region] += 1 / window;
  }
  return rates;
}

function metricsFor(session, t1) {
  const upto = Math.min(t1, processedUntil(session));
  const truthIn = session.spikes.filter((s) => s.t <= upto);
  const detIn = session.detections.filter((d) => d.t <= upto && d.cls === "tp");
  const fpIn = session.detections.filter((d) => d.t <= upto && d.cls === "fp");
  const tp = detIn.length;
  const fn = session.missed.filter((m) => m.t <= upto).length;
  const precision = tp + fpIn.length ? tp / (tp + fpIn.length) : null;
  const recall = truthIn.length ? tp / truthIn.length : null;
  const f1 = precision !== null && recall !== null && precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : null;
  const errors = detIn.map((d) => Math.hypot(...d.est_mm.map((v, i) => (v - d.truth[i]) * 1000))).sort((a, b) => a - b);
  const median = errors.length ? errors[Math.floor(errors.length / 2)] : null;
  const p90 = errors.length ? errors[Math.floor(errors.length * 0.9)] : null;
  return {
    t0: 0,
    t1: upto,
    reference: "simulator ground truth",
    detector: {
      name: "threshold_6sigma",
      note: "Negative 6 sigma threshold on the 300 Hz to 6 kHz band",
      n_true: truthIn.length,
      n_detected: tp + fpIn.length,
      tp,
      fp: fpIn.length,
      fn,
      precision,
      recall,
      f1,
      chance_f1: 0.04,
      recall_by_snr: [{ lo: 4, hi: 6, n: 20, recall: 0.6 }, { lo: 6, hi: null, n: 40, recall: 0.9 }],
    },
    localization: {
      method: "amplitude_centroid",
      baseline_subtracted: true,
      n: errors.length,
      median_um: median,
      p90_um: p90,
      null_control: { n: errors.length, median_um: median === null ? null : median * 1.6, spread_um: 12 },
      spread_um: 18,
      without_baseline: { median_um: median === null ? null : median * 1.2 },
      peak_channel_baseline: { median_um: median === null ? null : median * 1.4 },
      claim: "Accuracy against simulator ground truth on this session only.",
    },
    decoder: {
      available: true,
      reason: null,
      claim: "Synthetic held-out decoding, not live decoding of this view.",
      results: { spatial_frequency: { score: 0.71, chance: 0.5, unit: "accuracy" } },
    },
  };
}

function manifestFor(session) {
  const sites = Array.from({ length: 32 }, (_, ch) => {
    const y = TIP[1] + ch * 0.0155;
    const status = ch === 7 ? "dead" : ch === 19 ? "noisy" : "good";
    const region = REGIONS.find((r) => y * 1000 >= r.y_lo_um && y * 1000 <= r.y_hi_um)?.name ?? "CA1";
    return { ch, xyz_um: [TIP[0] * 1000, y * 1000, TIP[2] * 1000], pos_mm: [TIP[0], y, TIP[2]], region, status };
  });
  return {
    schema_version: 1,
    session_id: session.id,
    seed: session.controls.seed,
    duration_s: session.duration,
    sample_rate_hz: 30000,
    controls: session.controls,
    factory_version: "mock-0.0",
    truth_sha256: "0".repeat(64),
    priors: { name: "placeholder", status: "placeholder", version: "0", digest: "0", evidence: EVIDENCE_PLACEHOLDER },
    probe: {
      kind: "np1_32ch",
      trajectory: "lateral_visual",
      provenance: "Mock trajectory",
      sites,
      segments: REGIONS.map((r) => ({ region: r.name, y_lo_um: r.y_lo_um, y_hi_um: r.y_hi_um })),
      tip_mm: TIP,
      top_mm: TOP,
      up_mm: UP,
    },
    neurons: {
      id: NEURONS.map((n) => n.id),
      region: NEURONS.map((n) => n.region),
      cls: NEURONS.map((n) => n.cls),
      xyz_um: NEURONS.map((n) => n.xyz_um),
      pos_mm: NEURONS.map((n) => n.pos_mm),
      base_rate_hz: NEURONS.map((n) => n.base_rate_hz),
      amplitude_uv: NEURONS.map((n) => n.amplitude_uv),
      snr: NEURONS.map((n) => n.snr),
    },
    regions: REGIONS.map((r) => ({ name: r.name, n_neurons: NEURONS.filter((n) => n.region === r.name).length, color: r.color })),
    drift: { t_s: [0, session.duration], mid_um: [0, 0] },
    labels: {
      anatomy: "Anatomy from the Allen CCFv3 mouse atlas, mapped to viewer millimetres.",
      priors: "Placeholder priors: values are not calibrated to recordings.",
      metrics: "Metrics are accuracy against simulator ground truth.",
      flashes: "Flashes show true spikes for 60 ms of simulated time.",
    },
  };
}

function timelineFor(session, bins) {
  const t = Array.from({ length: bins }, (_, i) => (i / (bins - 1)) * session.duration);
  const region_rates_hz = {};
  for (const r of REGIONS) region_rates_hz[r.name] = t.map((x) => 6 + 4 * Math.sin(x * 0.7 + r.y_lo_um / 500));
  return {
    t,
    region_rates_hz,
    latent: { drive: t.map((x) => Math.sin(x * 0.4)), arousal: t.map((x) => Math.cos(x * 0.25)) },
    behavior: {
      stimulus: t.map((x) => (Math.floor(x / 3) % 2 === 0 ? 0.8 : 0)),
      choice: t.map((x) => Math.sin(x * 0.9) * 0.5),
      wheel: t.map((x) => Math.sin(x * 2.1) * 0.6),
      paw: t.map((x) => Math.abs(Math.sin(x * 3.3))),
      licks: t.map((x) => (Math.sin(x * 5.0) > 0.95 ? 1 : 0)),
      pupil: t.map((x) => 0.5 + 0.2 * Math.sin(x * 0.2)),
    },
    units: { stimulus: "contrast", choice: "signed", wheel: "a.u.", paw: "a.u.", licks: "events", pupil: "mm" },
    trials: [{ start: 0, stim_on: 1, first_move: 1.4, feedback: 1.6, end: 2.5, side: "left", contrast: 0.5, choice: "left", correct: true }],
    licks: t.filter((x) => Math.sin(x * 5.0) > 0.95),
  };
}

function json(res, status, body) {
  const text = JSON.stringify(body);
  res.writeHead(status, { "Content-Type": "application/json", "Cache-Control": "no-store" });
  res.end(text);
}

function handleRest(req, res, url) {
  const path = url.pathname.slice(BASE.length);
  const q = url.searchParams;
  if (req.method === "GET" && path === "/options") {
    return json(res, 200, {
      priors: [
        { name: "ibl_v1", status: "ibl-calibrated", evidence: EVIDENCE_IBL },
        { name: "placeholder", status: "placeholder", evidence: EVIDENCE_PLACEHOLDER },
      ],
      probes: ["linear32", "np1_32", "np1_384"],
      trajectories: {
        ibl_v1: [{ name: "lateral_visual", regions: ["VISp", "LGd", "CA1"] }],
        placeholder: [{ name: "lateral_visual", regions: ["VISp", "LGd", "CA1"] }],
      },
      behavior_modes: ["passive", "ibl_wheel", "paw", "reach"],
      decay_models: ["offset_reciprocal", "line_source", "exponential"],
      detectors: ["mearec_golden", "real_v2", "real_v2_fixed"],
      localizers: ["amplitude", "template", "beamform"],
      limits: { max_duration_s: 60, max_channels: 384, max_timeline_bins: 2000, max_heatmap_bins: 600, max_spikes_per_frame: 400 },
      defaults: controlsDefaults(),
    });
  }
  if (req.method === "POST" && path === "/sessions") {
    let body = "";
    req.on("data", (chunk) => (body += chunk));
    req.on("end", () => {
      let controls;
      try {
        controls = JSON.parse(body || "{}");
      } catch {
        return json(res, 422, { detail: "body is not JSON" });
      }
      if (controls.duration_s !== undefined && (controls.duration_s <= 0 || controls.duration_s > 120)) {
        return json(res, 422, { detail: "duration_s must be in (0, 120]" });
      }
      const id = `mock${createHash("sha1").update(body + Date.now()).digest("hex").slice(0, 8)}`;
      makeSession(id, { ...controlsDefaults(), ...controls });
      json(res, 200, { session_id: id });
    });
    return;
  }
  const match = /^\/sessions\/([^/]+)(\/.*)?$/.exec(path);
  if (!match) return json(res, 404, { detail: "not found" });
  const session = SESSIONS.get(match[1]);
  if (!session) return json(res, 404, { detail: "unknown session" });
  const rest = match[2] ?? "";
  if (rest === "") {
    return json(res, 200, {
      session_id: session.id,
      state: stateOf(session),
      message: stateOf(session) === "sampling" ? "Sampling the probe" : "Processing",
      processed_until_s: processedUntil(session),
      final_until_s: processedUntil(session),
      duration_s: session.duration,
      error: null,
    });
  }
  if (rest === "/manifest") {
    if (stateOf(session) !== "ready") return json(res, 409, { detail: "ground truth not ready" });
    return json(res, 200, manifestFor(session));
  }
  if (rest === "/timeline") return json(res, 200, timelineFor(session, Math.min(2000, Number(q.get("bins") ?? 2000))));
  if (rest === "/raster") {
    const t0 = Number(q.get("t0") ?? 0);
    const t1 = Number(q.get("t1") ?? session.duration);
    const max = Number(q.get("max_spikes") ?? 20000);
    const spikes = session.spikes.filter((s) => s.t >= t0 && s.t <= t1).slice(0, max);
    const dets = session.detections.filter((d) => d.t >= t0 && d.t <= t1);
    const misses = session.missed.filter((m) => m.t >= t0 && m.t <= t1);
    return json(res, 200, {
      t0,
      t1,
      spikes: { t: spikes.map((s) => s.t), n: spikes.map((s) => s.n) },
      detections: { t: dets.map((d) => d.t), ch: dets.map((d) => d.ch), cls: dets.map((d) => d.cls), k: dets.map((d) => d.k), n: dets.map((d) => (d.cls === "tp" ? d.n ?? -1 : -1)), est_um: dets.map((d) => d.est_mm.map((v) => v * 1000)) },
      missed: { s: misses.map((m) => m.s), n: misses.map((m) => m.n), t: misses.map((m) => m.t) },
      total_spikes: session.spikes.filter((s) => s.t >= t0 && s.t <= t1).length,
      shown_spikes: spikes.length,
      missed_total: misses.length,
      detections_total: dets.length,
      detections_shown: dets.length,
    });
  }
  const neuron = /^\/neurons\/(\d+)$/.exec(rest);
  if (neuron) {
    const n = NEURONS[Number(neuron[1])];
    if (!n) return json(res, 404, { detail: "no such neuron" });
    const t = Number(q.get("t") ?? 0);
    return json(res, 200, {
      id: n.id,
      region: n.region,
      cls: n.cls,
      xyz_um: n.xyz_um,
      ccf_um: [n.xyz_um[0] + 5739, n.xyz_um[1] + 3800, n.xyz_um[2] + 6600],
      base_rate_hz: n.base_rate_hz,
      amplitude_uv: n.amplitude_uv,
      snr: n.snr,
      rate_now_hz: n.base_rate_hz * (0.8 + 0.4 * rand()),
      rate_window_s: 0.5,
      recent_spikes_s: session.spikes.filter((s) => s.n === n.id && s.t <= t).slice(-20).map((s) => s.t),
      n_spikes: session.spikes.filter((s) => s.n === n.id).length,
      n_detected: session.detections.filter((d) => d.n === n.id).length,
      columns: { cell_type: n.cls, depth_um: Math.round(n.xyz_um[1]) },
    });
  }
  const event = /^\/events\/(\d+)$/.exec(rest);
  if (event) {
    const index = Number(event[1]);
    const detection = session.detections.find((d) => d.k === index);
    if (!detection) return json(res, 404, { detail: "no such event" });
    return json(res, 200, eventDetail(session, detection, index));
  }
  const missed = /^\/missed\/(\d+)$/.exec(rest);
  if (missed) {
    const s = Number(missed[1]);
    const m = session.missed.find((x) => x.s === s);
    if (!m) return json(res, 404, { detail: "no such spike" });
    const fake = { t: m.t, ch: 10, cls: "fn", n: m.n, est_mm: NEURONS[m.n].pos_mm, truth: NEURONS[m.n].pos_mm, k: -1 };
    return json(res, 200, { ...eventDetail(session, fake, -1), cls: "fn", estimate_xyz_um: null, error_um: null, reason: "Spike below threshold on all sites" });
  }
  if (rest === "/heatmap") {
    const t0 = Number(q.get("t0"));
    const t1 = Number(q.get("t1"));
    const bins = Math.min(600, Number(q.get("bins") ?? 300));
    const channels = Array.from({ length: 32 }, (_, i) => i);
    const values = channels.map((ch) =>
      Array.from({ length: bins }, (_, b) => {
        const t = t0 + ((t1 - t0) * (b + 0.5)) / bins;
        const near = session.spikes.find((s) => Math.abs(s.t - t) < 0.002 && Math.abs(Math.round((NEURONS[s.n].pos_mm[1] - TIP[1]) * 1000 / 15.5) - ch) < 3);
        return near ? -120 : 3 * gauss();
      }),
    );
    return json(res, 200, { t0, t1, channels, y_um: channels.map((c) => c * 15.5), bins, values_uv: values, kind: "signed extreme per bin" });
  }
  if (rest === "/metrics") {
    const t1 = q.get("t1") === null ? session.duration : Number(q.get("t1"));
    return json(res, 200, metricsFor(session, t1));
  }
  return json(res, 404, { detail: "not found" });
}

// ---- minimal WebSocket server --------------------------------------------

function wsFrame(payload) {
  const data = Buffer.from(payload);
  let header;
  if (data.length < 126) header = Buffer.from([0x81, data.length]);
  else if (data.length < 65536) {
    header = Buffer.alloc(4);
    header[0] = 0x81;
    header[1] = 126;
    header.writeUInt16BE(data.length, 2);
  } else {
    header = Buffer.alloc(10);
    header[0] = 0x81;
    header[1] = 127;
    header.writeBigUInt64BE(BigInt(data.length), 2);
  }
  return Buffer.concat([header, data]);
}

function parseClientFrames(session, buffer, onText) {
  let offset = 0;
  while (offset + 2 <= buffer.length) {
    const opcode = buffer[offset] & 0x0f;
    const masked = (buffer[offset + 1] & 0x80) !== 0;
    let length = buffer[offset + 1] & 0x7f;
    let pos = offset + 2;
    if (length === 126) {
      if (pos + 2 > buffer.length) break;
      length = buffer.readUInt16BE(pos);
      pos += 2;
    } else if (length === 127) {
      if (pos + 8 > buffer.length) break;
      length = Number(buffer.readBigUInt64BE(pos));
      pos += 8;
    }
    const maskLen = masked ? 4 : 0;
    if (pos + maskLen + length > buffer.length) break;
    const mask = masked ? buffer.subarray(pos, pos + 4) : null;
    pos += maskLen;
    const payload = Buffer.from(buffer.subarray(pos, pos + length));
    if (mask) for (let i = 0; i < payload.length; i += 1) payload[i] ^= mask[i % 4];
    if (opcode === 0x1) onText(payload.toString("utf8"));
    if (opcode === 0x8) session.closed = true;
    offset = pos + length;
  }
  return buffer.subarray(offset);
}

function attachSocket(socket, session) {
  const clientState = {
    clock: 0,
    speed: 1,
    playing: false,
    lastTick: Date.now(),
    unacked: 0,
    seq: 0,
    lastSpikeIndex: 0,
    lastDetIndex: 0,
    waiting: false,
  };
  let pending = Buffer.alloc(0);
  const send = (obj) => {
    if (!socket.destroyed) socket.write(wsFrame(JSON.stringify(obj)));
  };
  send({ type: "hello", v: 1, session_id: session.id, duration_s: session.duration, t: clientState.clock, speed: 1, playing: false });
  const tick = setInterval(() => {
    if (socket.destroyed) return clearInterval(tick);
    const now = Date.now();
    const elapsed = (now - clientState.lastTick) / 1000;
    clientState.lastTick = now;
    if (!clientState.playing) return;
    const processed = processedUntil(session);
    const t0 = clientState.clock;
    const target = Math.min(session.duration, t0 + elapsed * clientState.speed);
    const cap = Math.min(target, processed);
    if (cap <= t0 + 1e-9) {
      if (!clientState.waiting) {
        clientState.waiting = true;
        send({ type: "state", playing: true, speed: clientState.speed, t: t0, reason: "waiting for processing" });
      }
      return;
    }
    if (clientState.waiting) {
      clientState.waiting = false;
    }
    if (clientState.unacked >= 4) return; // merge: keep the clock, next frame covers more time
    clientState.clock = cap;
    clientState.seq += 1;
    clientState.unacked += 1;
    const spikes = session.spikes.filter((s) => s.t >= t0 && s.t < cap);
    const dets = session.detections.filter((d) => d.t >= t0 && d.t < cap && d.cls !== undefined);
    const frameDets = dets.filter((d) => d.k !== undefined);
    const rates = regionRates(session, cap);
    send({
      type: "frame",
      v: 1,
      seq: clientState.seq,
      t0,
      t1: cap,
      wall_ms: now,
      spikes: { i: spikes.map((s) => s.i), n: spikes.map((s) => s.n), t: spikes.map((s) => s.t) },
      detections: {
        k: frameDets.map((d) => d.k),
        t: frameDets.map((d) => d.t),
        ch: frameDets.map((d) => d.ch),
        cls: frameDets.map((d) => d.cls),
        n: frameDets.map((d) => d.n),
        est_mm: frameDets.map((d) => d.est_mm),
      },
      missed: {
        s: session.missed.filter((m) => m.t >= t0 && m.t < cap).map((m) => m.s),
        n: session.missed.filter((m) => m.t >= t0 && m.t < cap).map((m) => m.n),
        t: session.missed.filter((m) => m.t >= t0 && m.t < cap).map((m) => m.t),
      },
      spikes_total: spikes.length,
      spikes_dropped: Math.max(0, spikes.length - 400),
      region_rates_hz: rates,
      rate_window_s: 0.5,
      latent: { drive: Math.sin(cap * 0.4), arousal: Math.cos(cap * 0.25) },
      behavior: { stimulus: Math.floor(cap / 3) % 2 === 0 ? 0.8 : 0, wheel: Math.sin(cap * 2.1) * 0.6 },
      drift_um: 0,
      processed_until_s: processed,
      playing: true,
      speed: clientState.speed,
    });
  }, 33);
  socket.on("data", (chunk) => {
    pending = parseClientFrames(session, Buffer.concat([pending, chunk]), (text) => {
      const msg = JSON.parse(text);
      if (msg.type === "ack") clientState.unacked = Math.max(0, clientState.unacked - 1);
      if (msg.type === "play") {
        clientState.playing = true;
        clientState.lastTick = Date.now();
        send({ type: "state", playing: true, speed: clientState.speed, t: clientState.clock, reason: null });
      }
      if (msg.type === "pause") {
        clientState.playing = false;
        send({ type: "state", playing: false, speed: clientState.speed, t: clientState.clock, reason: null });
      }
      if (msg.type === "seek") {
        clientState.clock = Math.max(0, Math.min(msg.t, processedUntil(session)));
        clientState.unacked = 0;
        send({ type: "state", playing: clientState.playing, speed: clientState.speed, t: clientState.clock, reason: null });
      }
      if (msg.type === "speed") {
        clientState.speed = Math.max(0.01, Math.min(4, msg.value));
        send({ type: "state", playing: clientState.playing, speed: clientState.speed, t: clientState.clock, reason: null });
      }
      if (msg.type === "step") {
        clientState.clock = Math.max(0, Math.min(clientState.clock + msg.dt, processedUntil(session)));
        send({ type: "state", playing: clientState.playing, speed: clientState.speed, t: clientState.clock, reason: null });
      }
    });
    if (session.closed) socket.end();
  });
  socket.on("close", () => clearInterval(tick));
  socket.on("error", () => clearInterval(tick));
}

const server = createServer((req, res) => {
  const url = new URL(req.url ?? "/", "http://localhost");
  if (!url.pathname.startsWith(BASE)) {
    res.writeHead(404);
    return res.end();
  }
  handleRest(req, res, url);
});

server.on("upgrade", (req, socket) => {
  const url = new URL(req.url ?? "/", "http://localhost");
  const id = url.searchParams.get("session");
  const session = SESSIONS.get(id ?? "");
  if (!url.pathname.startsWith(`${BASE}/stream`) || !session) {
    socket.write("HTTP/1.1 404 Not Found\r\n\r\n");
    return socket.destroy();
  }
  const key = req.headers["sec-websocket-key"];
  const accept = createHash("sha1").update(`${key}258EAFA5-E914-47DA-95CA-C5AB0DC85B11`).digest("base64");
  socket.write(
    "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n" +
      `Sec-WebSocket-Accept: ${accept}\r\n\r\n`,
  );
  attachSocket(socket, session);
});

server.listen(PORT, "127.0.0.1", () => {
  console.log(`mock factory server on http://127.0.0.1:${PORT}${BASE}`);
});
