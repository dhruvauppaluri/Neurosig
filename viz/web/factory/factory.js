/* Brain Factory dashboard client. Coordinates are probe micrometers.
   Anatomy is a simplified mouse surface plus region envelopes, not Allen meshes.
   Spike flashes are visualization decay, not axonal travel. */

const REGION_COLORS = { VISp: [0.30, 0.79, 0.94], CA1: [0.97, 0.15, 0.52], MOs: [1.0, 0.82, 0.40], TH: [0.50, 0.89, 0.86] };
const MAX_FLASH = 240;
const NEURON_BUDGET = 256;
const EVENT_BUDGET = 4000;
const MAX_TIMELINE = EVENT_BUDGET;

const state = {
  session: null,
  view: "compare",
  t: 0,
  duration: 2,
  flashes: [],
  timeline: [],
  selectedNeuron: null,
  selectedEvent: null,
  isolate: null,
  yaw: 0.7,
  pitch: 0.35,
  dist: 9.5,
  dragging: false,
  lastX: 0,
  lastY: 0,
  frames: null,
  rateHistory: { t: [], VISp: [], CA1: [], MOs: [], TH: [] },
};

function $(id) { return document.getElementById(id); }

function colorFor(region) {
  return REGION_COLORS[region] || [0.75, 0.8, 0.85];
}

function umToScene(xyz) {
  return [xyz[0] * 0.012, xyz[1] * 0.012 - 2.4, xyz[2] * 0.012];
}

async function api(path, options) {
  const response = await fetch(path, options);
  const body = await response.json();
  if (!response.ok) throw new Error(body.error || body.detail || "request failed");
  return body;
}

function control(payload) {
  return api("/api/factory/v1/control", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  }).then((session) => {
    applySession(session);
    return session;
  });
}

function applySession(session) {
  state.session = session;
  state.duration = session.summary ? session.summary.duration_s : 2;
  $("factory-status").textContent =
    `Factory ${session.factory_version || "—"} · calibration ${session.calibration_status || "—"} · ` +
    `${session.n_neurons || 0} neurons · checksum ${(session.checksums && session.checksums.ground_truth_checksum || "").slice(0, 12)}`;
  $("honesty").textContent = [
    session.honesty && session.honesty.simulator,
    session.honesty && session.honesty.anatomy,
    session.honesty && session.honesty.priors,
    session.honesty && session.honesty.flash,
    session.honesty && session.honesty.glow,
  ].filter(Boolean).join(" ");
  const neuronBudget = session.neuron_budget || NEURON_BUDGET;
  const eventBudget = session.event_budget || EVENT_BUDGET;
  $("budget-note").textContent =
    `Render budget: NEURON_BUDGET ${neuronBudget} neurons and EVENT_BUDGET ${eventBudget} events. Drawing stops at those caps.`;
  const mode = session.controls && session.controls.behavior_mode;
  const info = session.behavior_modes && session.behavior_modes[mode];
  $("behavior-note").textContent = info ? info.reason : "";
  updateMetrics(session.metrics, session.playback);
}

function updateMetrics(metrics, playback) {
  if (!metrics) return;
  const t = playback ? playback.t_s : state.t;
  $("metrics").textContent =
    `GT spikes ${metrics.generated_spikes} · detections ${metrics.detected_events} · ` +
    `P ${fmt(metrics.precision)} R ${fmt(metrics.recall)} F1 ${fmt(metrics.f1)} vs simulator GT · ` +
    `loc median ${fmt(metrics.localization_median_um)} µm / p90 ${fmt(metrics.localization_tail_p90_um)} µm ` +
    `(baseline subtracted; null spread ${fmt(metrics.localization_null_spread_um)} µm) · ` +
    `decode R² ${fmt(metrics.decoder_r2)} (${metrics.decoder_target || "n/a"}) · ` +
    `t ${t.toFixed(3)} s · ${metrics.speed}× · dropped ${metrics.dropped_frames} · late ${metrics.late_frames} · ` +
    `latency ${fmt(metrics.backend_latency_ms)} ms`;
  $("clock").textContent = `t = ${t.toFixed(3)} s · view ${state.view} · flashes are visualization decay`;
}

function fmt(value) {
  return value == null || Number.isNaN(value) ? "n/a" : Number(value).toFixed(3);
}

function connect() {
  const protocol = location.protocol === "https:" ? "wss" : "ws";
  const socket = new WebSocket(`${protocol}://${location.host}/api/factory/v1/stream`);
  socket.onmessage = (event) => {
    const message = JSON.parse(event.data);
    if (message.type === "manifest") applySession({ ...message.payload, honesty: message.payload.honesty });
    if (message.type === "batch" || message.type === "state") {
      const payload = message.payload || {};
      state.t = message.t_s;
      if (payload.metrics) updateMetrics(payload.metrics, payload.playback || { t_s: message.t_s });
      if (payload.frames) state.frames = payload.frames;
      if (payload.region_rates && payload.region_rates.rates_hz) {
        state.rateHistory.t.push(message.t_s);
        ["VISp", "CA1", "MOs", "TH"].forEach((region) => {
          state.rateHistory[region].push(payload.region_rates.rates_hz[region] || 0);
        });
        if (state.rateHistory.t.length > 400) {
          state.rateHistory.t = state.rateHistory.t.slice(-400);
          ["VISp", "CA1", "MOs", "TH"].forEach((region) => {
            state.rateHistory[region] = state.rateHistory[region].slice(-400);
          });
        }
      }
      const flashes = payload.flash_events || [];
      const born = performance.now() / 1000;
      for (const item of flashes) state.flashes.push({ event: item, born });
      if (state.flashes.length > MAX_FLASH) state.flashes = state.flashes.slice(-MAX_FLASH);
      for (const item of flashes) {
        if (eventVisible(item)) state.timeline.push(item);
      }
      if (state.timeline.length > MAX_TIMELINE) state.timeline = state.timeline.slice(-MAX_TIMELINE);
      drawTimelines();
    }
  };
  socket.onclose = () => setTimeout(connect, 800);
}

function neuronBudget() {
  return (state.session && state.session.neuron_budget) || NEURON_BUDGET;
}

function eventBudget() {
  return (state.session && state.session.event_budget) || EVENT_BUDGET;
}

function renderedNeurons() {
  return ((state.session && state.session.neurons) || []).slice(0, neuronBudget());
}

function eventVisible(event) {
  if (!event) return false;
  if (state.view === "truth") return event.kind !== "detected_spike";
  if (state.view === "detector") return event.kind !== "ground_truth_spike";
  return true;
}

function visibleTimeline() {
  return state.timeline.filter(eventVisible).slice(-eventBudget());
}

function drawTimelines() {
  const duration = Math.max(state.duration, 0.001);
  drawRaster($("raster"), duration);
  drawSeries($("rates"), regionRateSeries(), duration, "population rate by region, 50 ms window");
  drawSeries($("latent"), latentSeries(), duration, "latent global/region factors");
  drawSeries($("behavior-trace"), behaviorSeries(), duration, "available behavior traces");
  drawEvents($("events"), duration);
  drawPreview();
  drawHeatmap();
}

async function rebuildTimeline() {
  if (!state.session) return;
  const duration = Math.max(state.duration, 0.001);
  const windowPayload = await api(`/api/factory/v1/window?t0=0&t1=${duration}`);
  const events = []
    .concat(windowPayload.truth_events || [])
    .concat(windowPayload.detector_events || [])
    .filter(eventVisible)
    .slice(0, eventBudget());
  state.timeline = events;
  if (windowPayload.frames) state.frames = windowPayload.frames;
  drawTimelines();
}

function regionRateSeries() {
  const colors = { VISp: "#4cc9f0", CA1: "#f72585", MOs: "#ffd166", TH: "#80ffdb" };
  return ["VISp", "CA1", "MOs", "TH"].map((region) => ({
    name: region,
    t: state.rateHistory.t,
    values: state.rateHistory[region],
    color: colors[region],
  }));
}

function latentSeries() {
  if (!state.frames) return [];
  const t = state.frames.t_s || [];
  const series = [];
  for (const [name, values] of Object.entries(state.frames.global_factors || {})) {
    series.push({ name, t, values, color: "#4cc9f0" });
  }
  return series;
}

function behaviorSeries() {
  if (!state.frames) return [];
  const t = state.frames.t_s || [];
  const wanted = ["stimulus_contrast", "choice", "wheel_velocity", "paw_speed", "lick", "pupil", "latent_movement"];
  const colors = ["#ffd166", "#f72585", "#4cc9f0", "#80ffdb", "#ffffff", "#c77dff", "#fb7185"];
  const out = [];
  wanted.forEach((name, i) => {
    const values = state.frames.behavior && state.frames.behavior[name];
    if (values) out.push({ name, t, values, color: colors[i] });
  });
  return out;
}

function drawRaster(canvas, duration) {
  const ctx = canvas.getContext("2d");
  const w = canvas.width, h = canvas.height;
  ctx.fillStyle = "#071018"; ctx.fillRect(0, 0, w, h);
  ctx.fillStyle = "#8aa8b8"; ctx.fillText("raster by region · truth spikes and detector events", 6, 12);
  const regions = ["VISp", "CA1", "MOs", "TH"];
  visibleTimeline().forEach((event) => {
    const x = (event.t_s / duration) * w;
    const row = Math.max(0, regions.indexOf(event.region_id));
    const y = 18 + row * 12;
    const rgb = colorFor(event.region_id);
    ctx.fillStyle = event.kind === "detected_spike" ? "#ffffff" : `rgb(${rgb.map((v) => Math.round(v * 255)).join(",")})`;
    ctx.fillRect(x, y, 2, 10);
  });
  ctx.fillStyle = "#4cc9f0";
  ctx.fillRect((state.t / duration) * w, 0, 1, h);
}

function drawSeries(canvas, series, duration, caption) {
  const ctx = canvas.getContext("2d");
  const w = canvas.width, h = canvas.height;
  ctx.fillStyle = "#071018"; ctx.fillRect(0, 0, w, h);
  ctx.fillStyle = "#8aa8b8"; ctx.fillText(caption, 6, 12);
  series.forEach((item) => {
    if (!item.values.length) return;
    let vmin = Math.min(...item.values), vmax = Math.max(...item.values);
    if (vmin === vmax) { vmin -= 1; vmax += 1; }
    ctx.strokeStyle = item.color; ctx.beginPath();
    item.values.forEach((value, i) => {
      const x = ((item.t[i] || 0) / duration) * w;
      const y = h - 6 - ((value - vmin) / (vmax - vmin)) * (h - 18);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
  });
  ctx.fillStyle = "#4cc9f0";
  ctx.fillRect((state.t / duration) * w, 0, 1, h);
}

function drawEvents(canvas, duration) {
  const ctx = canvas.getContext("2d");
  const w = canvas.width, h = canvas.height;
  ctx.fillStyle = "#071018"; ctx.fillRect(0, 0, w, h);
  ctx.fillStyle = "#8aa8b8"; ctx.fillText("detector events aligned with ground-truth spikes", 6, 12);
  visibleTimeline().forEach((event) => {
    const x = (event.t_s / duration) * w;
    ctx.fillStyle = event.kind === "detected_spike" ? "#80ffdb" : "#4cc9f0";
    ctx.fillRect(x, event.kind === "detected_spike" ? 16 : 24, 2, 8);
  });
}

function drawPreview() {
  const canvas = $("preview");
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "#071018"; ctx.fillRect(0, 0, canvas.width, canvas.height);
  const preview = state.frames && state.frames.channel_preview;
  const values = preview && preview.voltages_uv;
  ctx.fillStyle = "#8aa8b8";
  ctx.fillText(`ch ${preview ? preview.channel_id : "—"} preview, not full 30 kHz stream`, 6, 12);
  if (!values || !values.length) return;
  let vmin = Math.min(...values), vmax = Math.max(...values);
  if (vmin === vmax) { vmin -= 1; vmax += 1; }
  ctx.strokeStyle = "#80ffdb"; ctx.beginPath();
  values.forEach((value, i) => {
    const x = (i / (values.length - 1)) * canvas.width;
    const y = canvas.height - ((value - vmin) / (vmax - vmin)) * canvas.height;
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.stroke();
}

function drawHeatmap() {
  const canvas = $("heatmap");
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "#071018"; ctx.fillRect(0, 0, canvas.width, canvas.height);
  const heat = state.frames && state.frames.heatmap && state.frames.heatmap.abs_peak_uv;
  if (!heat || !heat.length) return;
  const rows = heat.length, cols = heat[0].length;
  let vmax = 1;
  heat.forEach((row) => row.forEach((v) => { vmax = Math.max(vmax, v); }));
  for (let y = 0; y < rows; y += 1) {
    for (let x = 0; x < cols; x += 1) {
      const n = heat[y][x] / vmax;
      ctx.fillStyle = `rgb(${Math.round(20 + 200 * n)},${Math.round(40 + 80 * n)},${Math.round(60 + 40 * n)})`;
      ctx.fillRect((x / cols) * canvas.width, (y / rows) * canvas.height, canvas.width / cols + 1, canvas.height / rows + 1);
    }
  }
}

/* Minimal WebGL renderer: instanced neuron points and spike flashes. */
function createGL(canvas) {
  const gl = canvas.getContext("webgl", { antialias: true });
  if (!gl) throw new Error("WebGL unavailable");
  const vs = `
    attribute vec3 position;
    attribute vec3 color;
    attribute float size;
    uniform mat4 mvp;
    varying vec3 vColor;
    void main() {
      vColor = color;
      gl_Position = mvp * vec4(position, 1.0);
      gl_PointSize = size;
    }`;
  const fs = `
    precision mediump float;
    varying vec3 vColor;
    void main() {
      vec2 p = gl_PointCoord * 2.0 - 1.0;
      if (dot(p,p) > 1.0) discard;
      gl_FragColor = vec4(vColor, 0.92);
    }`;
  function compile(type, src) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, src);
    gl.compileShader(shader);
    return shader;
  }
  const program = gl.createProgram();
  gl.attachShader(program, compile(gl.VERTEX_SHADER, vs));
  gl.attachShader(program, compile(gl.FRAGMENT_SHADER, fs));
  gl.linkProgram(program);
  gl.useProgram(program);
  return { gl, program };
}

function mat4Identity() {
  return new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]);
}
function mat4Mul(a, b) {
  const o = new Float32Array(16);
  for (let i = 0; i < 4; i += 1) {
    for (let j = 0; j < 4; j += 1) {
      o[j * 4 + i] = a[i] * b[j * 4] + a[4 + i] * b[j * 4 + 1] + a[8 + i] * b[j * 4 + 2] + a[12 + i] * b[j * 4 + 3];
    }
  }
  return o;
}
function perspective(fovy, aspect, near, far) {
  const f = 1 / Math.tan(fovy / 2);
  const o = new Float32Array(16);
  o[0] = f / aspect; o[5] = f; o[10] = (far + near) / (near - far); o[11] = -1;
  o[14] = (2 * far * near) / (near - far);
  return o;
}
function lookAt(eye, target) {
  let zx = eye[0] - target[0], zy = eye[1] - target[1], zz = eye[2] - target[2];
  let zl = Math.hypot(zx, zy, zz); zx /= zl; zy /= zl; zz /= zl;
  let xx = zz, xy = 0, xz = -zx;
  let xl = Math.hypot(xx, xy, xz) || 1; xx /= xl; xy /= xl; xz /= xl;
  const yx = zy * xz - zz * xy, yy = zz * xx - zx * xz, yz = zx * xy - zy * xx;
  const o = mat4Identity();
  o[0] = xx; o[1] = yx; o[2] = zx;
  o[4] = xy; o[5] = yy; o[6] = zy;
  o[8] = xz; o[9] = yz; o[10] = zz;
  o[12] = -(xx * eye[0] + xy * eye[1] + xz * eye[2]);
  o[13] = -(yx * eye[0] + yy * eye[1] + yz * eye[2]);
  o[14] = -(zx * eye[0] + zy * eye[1] + zz * eye[2]);
  return o;
}

function ellipsoidPoints(center, radii, nLat, nLon) {
  const pts = [];
  for (let i = 0; i <= nLat; i += 1) {
    const v = i / nLat, phi = v * Math.PI;
    for (let j = 0; j <= nLon; j += 1) {
      const u = j / nLon, th = u * Math.PI * 2;
      pts.push([
        center[0] + radii[0] * Math.sin(phi) * Math.cos(th),
        center[1] + radii[1] * Math.cos(phi),
        center[2] + radii[2] * Math.sin(phi) * Math.sin(th),
      ]);
    }
  }
  return pts;
}

function startRenderer() {
  const canvas = $("brain");
  const pack = createGL(canvas);
  const gl = pack.gl;
  const posBuf = gl.createBuffer();
  const colBuf = gl.createBuffer();
  const sizeBuf = gl.createBuffer();
  const locP = gl.getAttribLocation(pack.program, "position");
  const locC = gl.getAttribLocation(pack.program, "color");
  const locS = gl.getAttribLocation(pack.program, "size");
  const locM = gl.getUniformLocation(pack.program, "mvp");

  function resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 1.75);
    canvas.width = Math.floor(canvas.clientWidth * dpr);
    canvas.height = Math.floor(canvas.clientHeight * dpr);
    gl.viewport(0, 0, canvas.width, canvas.height);
  }
  window.addEventListener("resize", resize);
  resize();

  canvas.addEventListener("mousedown", (event) => {
    state.dragging = true; state.lastX = event.clientX; state.lastY = event.clientY;
  });
  window.addEventListener("mouseup", () => { state.dragging = false; });
  window.addEventListener("mousemove", (event) => {
    if (!state.dragging) return;
    state.yaw += (event.clientX - state.lastX) * 0.01;
    state.pitch = Math.max(-1.2, Math.min(1.2, state.pitch + (event.clientY - state.lastY) * 0.01));
    state.lastX = event.clientX; state.lastY = event.clientY;
  });
  canvas.addEventListener("wheel", (event) => {
    event.preventDefault();
    state.dist = Math.max(3, Math.min(24, state.dist + event.deltaY * 0.01));
  }, { passive: false });
  canvas.addEventListener("click", (event) => pick(canvas, event));

  function frame() {
    resize();
    gl.clearColor(0.03, 0.05, 0.08, 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    const aspect = canvas.width / Math.max(1, canvas.height);
    const eye = [
      state.dist * Math.cos(state.pitch) * Math.sin(state.yaw),
      state.dist * Math.sin(state.pitch),
      state.dist * Math.cos(state.pitch) * Math.cos(state.yaw),
    ];
    const mvp = mat4Mul(perspective(Math.PI / 4, aspect, 0.1, 80), lookAt(eye, [0, 0, 0]));
    gl.uniformMatrix4fv(locM, false, mvp);

    const positions = [];
    const colors = [];
    const sizes = [];
    function add(xyz, color, size) {
      positions.push(xyz[0], xyz[1], xyz[2]);
      colors.push(color[0], color[1], color[2]);
      sizes.push(size);
    }

    const session = state.session;
    if (session) {
      const surface = ellipsoidPoints([0.4, 0.2, 0], [2.6, 3.4, 2.1], 10, 16);
      surface.forEach((p) => add(p, [0.55, 0.48, 0.46], 3.0));
      (session.regions || []).forEach((region) => {
        if (state.isolate && region.region_id !== state.isolate) return;
        const c = umToScene(region.center_um);
        const r = region.radii_um.map((v) => v * 0.012);
        const rgb = colorFor(region.region_id);
        ellipsoidPoints(c, r, 6, 10).forEach((p) => add(p, rgb, 4.0));
      });
      (session.electrodes || []).forEach((site) => {
        add(umToScene(site.xyz_um), site.dead ? [0.3, 0.3, 0.3] : [0.95, 0.3, 0.45], 7);
      });
      if (state.view !== "detector") {
        renderedNeurons().forEach((neuron) => {
          if (state.isolate && neuron.region !== state.isolate) return;
          const selected = state.selectedNeuron === neuron.neuron_id;
          add(umToScene(neuron.xyz_um), selected ? [1, 1, 1] : colorFor(neuron.region), selected ? 11 : 6);
        });
      }
      if ($("trail").checked && session.drift) {
        const drift = session.drift.drift_um || [];
        const t = session.drift.t_s || [];
        for (let i = 0; i < drift.length; i += 1) {
          if (t[i] > state.t) break;
          add([0.15, drift[i] * 0.012 - 2.4, 0.15], [0.7, 0.7, 0.3], 3);
        }
      }
      const now = performance.now() / 1000;
      state.flashes = state.flashes.filter((flash) => now - flash.born < 0.45);
      state.flashes.forEach((flash) => {
        const age = now - flash.born;
        const fade = Math.exp(-age / 0.18);
        const event = flash.event;
        if (state.view === "truth" && event.kind === "detected_spike") return;
        if (state.view === "detector" && event.kind === "ground_truth_spike") return;
        const xyz = umToScene(event.xyz_um || [0, 0, 0]);
        if (event.kind === "detected_spike") add(xyz, [0.5, 1.0, 0.86], 8 + 10 * fade);
        else add(xyz, [0.3, 0.8, 1.0], 7 + 9 * fade);
      });
      if (state.selectedEvent && state.selectedEvent.localization && state.selectedEvent.localization.estimate_xyz_um) {
        add(umToScene(state.selectedEvent.localization.estimate_xyz_um), [1, 1, 1], 12);
      }
      if (state.selectedEvent && state.selectedEvent.event) {
        add(umToScene(state.selectedEvent.event.xyz_um), [1.0, 0.4, 0.4], 12);
      }
    }

    gl.bindBuffer(gl.ARRAY_BUFFER, posBuf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(positions), gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(locP);
    gl.vertexAttribPointer(locP, 3, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, colBuf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(colors), gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(locC);
    gl.vertexAttribPointer(locC, 3, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, sizeBuf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(sizes), gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(locS);
    gl.vertexAttribPointer(locS, 1, gl.FLOAT, false, 0, 0);
    gl.drawArrays(gl.POINTS, 0, sizes.length);
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
}

function pick(canvas, event) {
  const session = state.session;
  if (!session) return;
  const rect = canvas.getBoundingClientRect();
  const x = event.clientX - rect.left;
  const y = event.clientY - rect.top;
  let best = null;
  let bestD = 18;
  renderedNeurons().forEach((neuron) => {
    const p = project(canvas, umToScene(neuron.xyz_um));
    const d = Math.hypot(p[0] - x, p[1] - y);
    if (d < bestD) { bestD = d; best = neuron; }
  });
  if (best) {
    state.selectedNeuron = best.neuron_id;
    api(`/api/factory/v1/neuron/${best.neuron_id}`).then((info) => {
      $("inspect").innerHTML =
        `<strong>Neuron ${info.neuron_id}</strong><br>` +
        `region ${info.region} · ${info.cell_class} / ${info.waveform_class}<br>` +
        `xyz_um [${info.xyz_um.map((v) => v.toFixed(2)).join(", ")}] (${info.coordinate_frame})<br>` +
        `baseline ${info.baseline_rate_hz.toFixed(2)} Hz · current ${info.current_rate_hz.toFixed(2)} Hz ` +
        `in ${info.rate_window_s} s window<br>` +
        `recent spikes: ${info.recent_spike_times_s.map((t) => t.toFixed(4)).join(", ") || "none"}<br>` +
        `prior ${info.prior_status}`;
    });
    return;
  }
  const hit = [...visibleTimeline()].reverse().find((item) => Math.abs(item.t_s - state.t) < 0.05);
  if (hit) inspectEvent(hit.event_id);
}

function inspectEvent(eventId) {
  api(`/api/factory/v1/event/${encodeURIComponent(eventId)}`).then((info) => {
    state.selectedEvent = info;
    const loc = info.localization || {};
    const snip = info.snippet || {};
    $("inspect").innerHTML =
      `<strong>Event ${info.event.event_id}</strong><br>` +
      `t ${info.event.t_s.toFixed(4)} s · ${info.event.kind}<br>` +
      `classification ${info.detector_classification || info.event.classification || "n/a"}<br>` +
      `peak ch ${snip.peak_channel} · amp ${fmt(snip.amplitude_uv)} µV · SNR ${fmt(snip.snr)}<br>` +
      `xyz [${(info.event.xyz_um || []).map((v) => Number(v).toFixed(2)).join(", ")}] probe_um<br>` +
      `localization truth ${JSON.stringify(loc.truth_xyz_um)} · estimate ${JSON.stringify(loc.estimate_xyz_um)} · ` +
      `error ${fmt(loc.error_um)} µm<br>` +
      `baseline subtraction ${String(loc.baseline_subtraction)} · null spread ${fmt(loc.null_control && loc.null_control.null_baseline_subtracted_spread_um)} µm<br>` +
      `${loc.note || ""}`;
  }).catch((err) => {
    $("inspect").textContent = err.message;
  });
}

function project(canvas, xyz) {
  const aspect = canvas.clientWidth / Math.max(1, canvas.clientHeight);
  const eye = [
    state.dist * Math.cos(state.pitch) * Math.sin(state.yaw),
    state.dist * Math.sin(state.pitch),
    state.dist * Math.cos(state.pitch) * Math.cos(state.yaw),
  ];
  const mvp = mat4Mul(perspective(Math.PI / 4, aspect, 0.1, 80), lookAt(eye, [0, 0, 0]));
  const x = xyz[0], y = xyz[1], z = xyz[2];
  const cx = mvp[0] * x + mvp[4] * y + mvp[8] * z + mvp[12];
  const cy = mvp[1] * x + mvp[5] * y + mvp[9] * z + mvp[13];
  const cw = mvp[3] * x + mvp[7] * y + mvp[11] * z + mvp[15];
  return [((cx / cw) * 0.5 + 0.5) * canvas.clientWidth, ((-cy / cw) * 0.5 + 0.5) * canvas.clientHeight];
}

function gatherGeneratePayload() {
  const drift = Number($("drift").value);
  const dead = Number($("dead").value);
  return {
    generate: true,
    seed: Number($("seed").value),
    duration_s: 2.0,
    n_neurons: Number($("n-neurons").value),
    rate_scale: Number($("rate").value),
    snr_scale: Number($("snr").value),
    noise_uv: Number($("noise").value),
    overlap_pair_fraction: Number($("overlap").value),
    drift_speed_um_per_s: drift > 0 ? drift : null,
    dead_channel_fraction: dead > 0 ? dead : null,
    region_weights: {
      VISp: Number($("w-VISp").value),
      CA1: Number($("w-CA1").value),
      MOs: Number($("w-MOs").value),
      TH: Number($("w-TH").value),
    },
    behavior_mode: $("behavior").value,
    calibration_choice: $("calibration").value,
    live_generation: $("live").checked,
    selected_channel: Number($("channel").value),
    view: state.view,
    speed: Number($("speed").value),
    show_drift_trail: $("trail").checked,
  };
}

function bind() {
  $("generate").onclick = () => {
    if ($("behavior").value === "reaching_latent") {
      $("behavior-note").textContent =
        "Unavailable: the existing mouse generator does not produce a reaching-latent trajectory. No reaching trace is invented.";
      return;
    }
    state.timeline = [];
    state.flashes = [];
    state.rateHistory = { t: [], VISp: [], CA1: [], MOs: [], TH: [] };
    control(gatherGeneratePayload()).then(() => rebuildTimeline()).catch((err) => { $("behavior-note").textContent = err.message; });
  };
  $("play").onclick = () => control({ play: true });
  $("pause").onclick = () => control({ pause: true });
  $("step").onclick = () => control({ step: true, step_s: 1 / 30 });
  $("speed").onchange = () => control({ speed: Number($("speed").value) });
  $("scrub").oninput = () => {
    const t = (Number($("scrub").value) / 1000) * state.duration;
    control({ seek_s: t }).then(() => rebuildTimeline()).catch((err) => {
      $("behavior-note").textContent = err.message;
    });
  };
  $("channel").onchange = () => control({ selected_channel: Number($("channel").value) });
  $("isolate").onchange = () => {
    state.isolate = $("isolate").value || null;
    control({ isolate_region: state.isolate });
  };
  $("behavior").onchange = () => {
    const mode = $("behavior").value;
    if (mode === "reaching_latent") {
      $("behavior-note").textContent =
        "Unavailable: the existing mouse generator does not produce a reaching-latent trajectory. Monkey reaching files are not mixed with mouse priors.";
    }
  };
  document.querySelectorAll("[data-view]").forEach((button) => {
    button.onclick = () => {
      state.view = button.getAttribute("data-view");
      document.querySelectorAll("[data-view]").forEach((item) => item.classList.toggle("active", item === button));
      control({ view: state.view }).then(() => rebuildTimeline()).catch((err) => {
        $("behavior-note").textContent = err.message;
      });
    };
  });
  document.querySelectorAll("[data-cam]").forEach((button) => {
    button.onclick = () => {
      const cam = button.getAttribute("data-cam");
      if (cam === "sagittal") { state.yaw = 1.57; state.pitch = 0.05; }
      else if (cam === "probe") { state.yaw = 0.1; state.pitch = 0.05; state.dist = 6; }
      else { state.yaw = 0.7; state.pitch = 0.35; state.dist = 9.5; }
    };
  });
  $("events").onclick = (event) => {
    const rect = event.currentTarget.getBoundingClientRect();
    const ratio = (event.clientX - rect.left) / rect.width;
    const t = ratio * state.duration;
    const hit = visibleTimeline().find((item) => Math.abs(item.t_s - t) < 0.02);
    if (hit) inspectEvent(hit.event_id);
    else control({ seek_s: t });
  };
}

bind();
startRenderer();
connect();
api("/api/factory/v1/session").then((session) => {
  applySession(session);
  return rebuildTimeline();
}).catch((err) => {
  $("metrics").textContent = err.message;
});
