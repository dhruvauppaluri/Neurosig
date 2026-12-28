// Orchestrates REST calls, the stream, throttled refreshes and the store. React components call these methods only.
import { api, FactoryStream, loadRegionMeta, probeModel, type ResumePoint } from "./client.ts";
import { applyFrame, drawnPlayhead, ingestRaster, moveClock, resetClock } from "./frameLog";
import type { FactoryStore } from "./store";
import { windowFor, clampToSession, type TimeWindow } from "./timeAxis";
import type { Controls, EventDetail, ServerMessage, ViewMode } from "./types";
import type { CameraPreset } from "./viewer";

const MODEL_URL = "/models/mouse-ccf.glb";
const STATUS_POLL_MS = 400;
const METRICS_POLL_MS = 1000;
const RASTER_THROTTLE_MS = 250;
const RASTER_PLAYING_REFRESH_MS = 1000;
const RASTER_PROCESSED_STEP_S = 0.25;
const RECENT_THROTTLE_MS = 150;
const HEATMAP_THROTTLE_MS = 400;
const SEEK_THROTTLE_MS = 60;
const RECENT_WINDOW_S = 1;
const HEATMAP_HALF_WINDOW_S = 0.25;
const HEATMAP_BINS = 300;
const RASTER_MAX_SPIKES = 20000;
const RECENT_MAX_SPIKES = 2000;

/** Runs `fn` at most once per `delayMs`, always with the latest arguments captured by the closure. */
class Throttle {
  private timer: ReturnType<typeof setTimeout> | null = null;
  private readonly delayMs: number;
  private readonly fn: () => void;

  constructor(delayMs: number, fn: () => void) {
    this.delayMs = delayMs;
    this.fn = fn;
  }

  trigger(): void {
    if (this.timer !== null) return;
    this.timer = setTimeout(() => {
      this.timer = null;
      this.fn();
    }, this.delayMs);
  }

  cancel(): void {
    if (this.timer !== null) clearTimeout(this.timer);
    this.timer = null;
  }
}

export class FactoryController {
  private stream: FactoryStream | null = null;
  private genToken = 0;
  private pollTimer: ReturnType<typeof setTimeout> | null = null;
  private metricsTimer: ReturnType<typeof setInterval> | null = null;
  private syncTimer: ReturnType<typeof setInterval> | null = null;
  private readonly rasterThrottle: Throttle;
  private readonly recentThrottle: Throttle;
  private readonly heatmapThrottle: Throttle;
  private readonly seekThrottle: Throttle;
  private pendingSeek: number | null = null;
  private lastHeatmapCenter: number | null = null;
  private metricsBusy = false;
  private rasterSerial = 0;
  private lastRasterWall = -Infinity;
  private lastRasterWindow: TimeWindow | null = null;
  private lastRasterProcessed = 0;
  private recentSerial = 0;
  private heatmapSerial = 0;
  private disposed = false;

  constructor(
    readonly store: FactoryStore,
    private readonly clock: () => number = () => performance.now(),
  ) {
    this.rasterThrottle = new Throttle(RASTER_THROTTLE_MS, () => void this.refreshRaster());
    this.recentThrottle = new Throttle(RECENT_THROTTLE_MS, () => void this.refreshRecent());
    this.heatmapThrottle = new Throttle(HEATMAP_THROTTLE_MS, () => void this.refreshHeatmap());
    this.seekThrottle = new Throttle(SEEK_THROTTLE_MS, () => this.flushSeek());
  }

  // ---- startup ------------------------------------------------------------

  async init(): Promise<void> {
    this.disposed = false;
    if (this.syncTimer !== null) clearInterval(this.syncTimer);
    this.syncTimer = setInterval(() => this.syncLive(), 200);
    const [optionsResult, regionMeta] = await Promise.allSettled([api.getOptions(), loadRegionMeta()]);
    if (optionsResult.status === "fulfilled") {
      const options = optionsResult.value;
      this.store.patch({ options, priorsName: options.defaults.priors, seed: options.defaults.seed }, true);
    } else {
      this.store.patch({ optionsError: errorText(optionsResult.reason) }, true);
    }
    this.store.patch({ regionMeta: regionMeta.status === "fulfilled" ? regionMeta.value : null }, true);
    const modelAvailable = await probeModel(MODEL_URL);
    this.store.patch(
      {
        modelAvailable,
        modelError: modelAvailable ? null : `Anatomy model not found at ${MODEL_URL}. Drawing the probe only.`,
      },
      true,
    );
  }

  dispose(): void {
    this.disposed = true;
    this.genToken += 1;
    this.store.dispose();
    this.stream?.close();
    this.stream = null;
    this.clearTimers();
  }

  private clearTimers(): void {
    if (this.pollTimer !== null) clearTimeout(this.pollTimer);
    if (this.metricsTimer !== null) clearInterval(this.metricsTimer);
    if (this.syncTimer !== null) clearInterval(this.syncTimer);
    this.pollTimer = null;
    this.metricsTimer = null;
    this.syncTimer = null;
    this.rasterThrottle.cancel();
    this.recentThrottle.cancel();
    this.heatmapThrottle.cancel();
    this.seekThrottle.cancel();
  }

  // ---- generation ---------------------------------------------------------

  async generate(controls: Controls): Promise<void> {
    const token = ++this.genToken;
    this.stream?.close();
    this.stream = null;
    if (this.pollTimer !== null) clearTimeout(this.pollTimer);
    if (this.metricsTimer !== null) clearInterval(this.metricsTimer);
    this.metricsTimer = null;
    this.store.patch(
      {
        generating: true,
        generationError: null,
        apiError: null,
        sessionId: null,
        status: null,
        manifest: null,
        timeline: null,
        metrics: null,
        raster: null,
        heatmap: null,
        selection: null,
        neuronDetail: null,
        eventDetail: null,
        detailError: null,
        seed: controls.seed,
        priorsName: controls.priors,
        connection: "idle",
        connectionDetail: null,
      },
      true,
    );
    resetClock(this.store.log, 0, false, 1, this.clock());
    try {
      const { session_id } = await api.createSession(controls);
      if (token !== this.genToken || this.disposed) return;
      this.store.patch({ sessionId: session_id }, true);
      this.poll(session_id, token);
      this.metricsTimer = setInterval(() => void this.pollMetrics(session_id, token), METRICS_POLL_MS);
    } catch (error) {
      if (token !== this.genToken) return;
      this.store.patch({ generating: false, generationError: errorText(error) }, true);
    }
  }

  private poll(id: string, token: number): void {
    this.pollTimer = setTimeout(() => void this.pollStatus(id, token), STATUS_POLL_MS);
  }

  private async pollStatus(id: string, token: number): Promise<void> {
    try {
      const status = await api.getStatus(id);
      if (token !== this.genToken || this.disposed) return;
      this.store.patch({ status }, true);
      // Paused sessions get no frames, so the processed frontier must come from status to clamp the playhead.
      this.store.log.processedUntil = Math.max(this.store.log.processedUntil, status.processed_until_s);
      if (status.state === "failed") {
        this.store.patch({ generating: false, generationError: status.error ?? status.message }, true);
        this.stopMetrics();
        return;
      }
      if ((status.state === "processing" || status.state === "ready") && this.stream === null) {
        this.openStream(id, token);
      }
      // Truth is complete once processing starts, so the scene and timelines do not wait for the trace.
      if (status.state === "processing" && this.store.getState().manifest === null) await this.loadTruth(id, token);
      if (status.state === "ready") {
        await this.onReady(id, token);
        return;
      }
      this.poll(id, token);
    } catch (error) {
      if (token !== this.genToken) return;
      this.store.patch({ apiError: errorText(error) }, true);
      this.poll(id, token);
    }
  }

  private async loadTruth(id: string, token: number): Promise<void> {
    const [manifest, timeline] = await Promise.all([api.getManifest(id), api.getTimeline(id)]);
    if (token !== this.genToken || this.disposed) return;
    // Default behaviour lanes: the first three series the session actually has.
    this.store.patch({ manifest, timeline, visibleBehavior: Object.keys(timeline.behavior).slice(0, 3) }, true);
    this.rasterThrottle.trigger();
  }

  private async onReady(id: string, token: number): Promise<void> {
    try {
      if (this.store.getState().manifest === null) await this.loadTruth(id, token);
      if (token !== this.genToken) return;
      this.store.patch({ generating: false }, true);
      void this.pollMetrics(id, token);
      this.rasterThrottle.trigger();
      this.recentThrottle.trigger();
      this.lastHeatmapCenter = null;
      this.heatmapThrottle.trigger();
    } catch (error) {
      if (token !== this.genToken) return;
      this.store.patch({ generating: false, apiError: errorText(error) }, true);
    }
  }

  private stopMetrics(): void {
    if (this.metricsTimer !== null) clearInterval(this.metricsTimer);
    this.metricsTimer = null;
  }

  private async pollMetrics(id: string, token: number): Promise<void> {
    // The backend answers 409 until some time is processed; do not ask before then.
    const status = this.store.getState().status?.state;
    if (status !== "processing" && status !== "ready") return;
    if (this.metricsBusy) return;
    this.metricsBusy = true;
    const started = this.clock();
    try {
      const playhead = this.store.log.playhead;
      const metrics = await api.getMetrics(id, playhead > 0 ? playhead : undefined);
      if (token !== this.genToken) return;
      this.store.patch({ metrics, restLatencyMs: this.clock() - started }, false);
    } catch {
      // Metrics are over processed time only; a 409/400 before any data is expected and not an error.
    } finally {
      this.metricsBusy = false;
    }
  }

  // ---- stream -------------------------------------------------------------

  private openStream(id: string, token: number): void {
    const stream = new FactoryStream(
      id,
      {
        onMessage: (message, arrival) => {
          if (token !== this.genToken) return;
          this.onMessage(message, arrival);
        },
        onConnection: (connection, detail) => {
          if (token !== this.genToken) return;
          this.store.patch({ connection, connectionDetail: detail }, true);
        },
        getResume: (): ResumePoint => ({
          t: this.store.log.playhead,
          speed: this.store.log.speed,
          playing: this.store.log.playing,
        }),
      },
    );
    this.stream = stream;
    stream.connect();
  }

  private onMessage(message: ServerMessage, arrival: number): void {
    const log = this.store.log;
    switch (message.type) {
      case "hello":
        resetClock(log, message.t, message.playing, message.speed, arrival);
        this.recentThrottle.trigger();
        return;
      case "frame":
        applyFrame(log, message, arrival);
        return;
      case "state":
        moveClock(log, message.t, message.playing, message.speed, arrival);
        this.store.patch({ live: { ...this.store.getState().live, waitingReason: message.reason } }, true);
        return;
      case "error":
        this.store.patch({ apiError: message.message }, true);
        return;
      default:
        return;
    }
  }

  // ---- transport ----------------------------------------------------------

  private get duration(): number {
    return this.store.getState().manifest?.duration_s ?? this.store.getState().status?.duration_s ?? 0;
  }

  play(): void {
    this.stream?.send({ type: "play" });
    moveClock(this.store.log, this.store.log.playhead, true, this.store.log.speed, this.clock());
  }

  pause(): void {
    this.stream?.send({ type: "pause" });
    moveClock(this.store.log, this.store.log.playhead, false, this.store.log.speed, this.clock());
    this.recentThrottle.trigger();
    this.rasterThrottle.trigger();
  }

  togglePlay(): void {
    if (this.store.log.playing) this.pause();
    else this.play();
  }

  setSpeed(value: number): void {
    this.stream?.send({ type: "speed", value });
    moveClock(this.store.log, this.store.log.playhead, this.store.log.playing, value, this.clock());
  }

  step(dt: number): void {
    const target = clampToSession(this.store.log.playhead + dt, this.duration);
    this.seek(target);
    this.stream?.send({ type: "step", dt });
  }

  /** Moves the playhead. Throttled to the server; the local playhead moves immediately. */
  seek(t: number): void {
    const target = clampToSession(t, this.duration);
    resetClock(this.store.log, target, this.store.log.playing, this.store.log.speed, this.clock());
    this.pendingSeek = target;
    this.seekThrottle.trigger();
    this.recentThrottle.trigger();
  }

  private flushSeek(): void {
    if (this.pendingSeek === null) return;
    this.stream?.send({ type: "seek", t: this.pendingSeek });
    this.pendingSeek = null;
  }

  // ---- selection and detail -------------------------------------------------

  selectNeuron(neuron: number): void {
    this.store.patch({ selection: { kind: "neuron", id: neuron }, eventDetail: null, detailError: null }, true);
    void this.loadNeuron(neuron);
  }

  selectDetection(index: number): void {
    this.store.patch({ selection: { kind: "detection", id: index }, neuronDetail: null, detailError: null }, true);
    void this.loadEvent(() => api.getEvent(this.requireSession(), index), index < 0);
  }

  selectMissed(spikeIndex: number): void {
    this.store.patch({ selection: { kind: "missed", id: spikeIndex }, neuronDetail: null, detailError: null }, true);
    void this.loadEvent(() => api.getMissed(this.requireSession(), spikeIndex), spikeIndex < 0);
  }

  clearSelection(): void {
    this.store.patch({ selection: null, neuronDetail: null, eventDetail: null, detailError: null }, true);
  }

  private requireSession(): string {
    const id = this.store.getState().sessionId;
    if (!id) throw new Error("No session");
    return id;
  }

  private async loadNeuron(neuron: number): Promise<void> {
    const token = this.genToken;
    try {
      const detail = await api.getNeuron(this.requireSession(), neuron, this.store.log.playhead);
      if (token !== this.genToken) return;
      this.store.patch({ neuronDetail: detail, detailError: null }, true);
    } catch (error) {
      if (token !== this.genToken) return;
      this.store.patch({ detailError: errorText(error) }, true);
    }
  }

  private async loadEvent(fetchDetail: () => Promise<EventDetail>, unknownIndex: boolean): Promise<void> {
    const token = this.genToken;
    if (unknownIndex) {
      this.store.patch(
        { detailError: "This event has no index in the loaded data. Play through it to receive its index." },
        true,
      );
      return;
    }
    try {
      const detail = await fetchDetail();
      if (token !== this.genToken) return;
      this.store.patch({ eventDetail: detail, detailError: null }, true);
    } catch (error) {
      if (token !== this.genToken) return;
      this.store.patch({ detailError: errorText(error) }, true);
    }
  }

  // ---- refreshes ----------------------------------------------------------

  /** Raster for the current view window. Re-run when the window or the session changes. */
  async refreshRaster(): Promise<void> {
    const state = this.store.getState();
    const id = state.sessionId;
    if (!id || !state.manifest) return;
    const serial = ++this.rasterSerial;
    this.lastRasterWall = this.clock();
    const window = windowFor(state.manifest.duration_s, state.windowLengthS, this.store.log.playhead);
    this.lastRasterWindow = window;
    this.lastRasterProcessed = this.store.log.processedUntil;
    // While the trace is processed, ask only for the part whose matches are final; the rest follows as it completes.
    const t1 = Math.min(window.t1, state.status?.final_until_s ?? 0);
    if (t1 <= window.t0) return;
    try {
      const raster = await api.getRaster(id, window.t0, t1, RASTER_MAX_SPIKES);
      if (serial !== this.rasterSerial) return;
      this.store.patch({ raster, apiError: null }, true);
    } catch (error) {
      if (serial !== this.rasterSerial) return;
      this.store.patch({ apiError: errorText(error) }, true);
    }
  }

  /** Recent raw samples around the playhead, so the scene and lanes are populated after a seek. */
  async refreshRecent(): Promise<void> {
    const state = this.store.getState();
    const id = state.sessionId;
    if (!id || !state.manifest) return;
    const t1 = this.store.log.playhead;
    // The backend rejects an empty window (t0 == t1 == 0); nothing has happened yet at the session start.
    if (t1 <= 0) return;
    const serial = ++this.recentSerial;
    const t0 = Math.max(0, t1 - RECENT_WINDOW_S);
    try {
      const raster = await api.getRaster(id, t0, t1, RECENT_MAX_SPIKES);
      if (serial !== this.recentSerial) return;
      ingestRaster(this.store.log, raster, t0, t1);
    } catch {
      // Recent markers are optional; the next frame or seek will retry.
    }
  }

  private async refreshHeatmap(): Promise<void> {
    const state = this.store.getState();
    const id = state.sessionId;
    if (!id || !state.manifest) return;
    const center = this.store.log.playhead;
    const serial = ++this.heatmapSerial;
    this.lastHeatmapCenter = center;
    const t0 = Math.max(0, center - HEATMAP_HALF_WINDOW_S);
    const t1 = Math.min(state.manifest.duration_s, center + HEATMAP_HALF_WINDOW_S);
    try {
      const heatmap = await api.getHeatmap(id, t0, t1, HEATMAP_BINS, state.heatmapView);
      if (serial !== this.heatmapSerial) return;
      this.store.patch({ heatmap, heatmapError: null }, true);
    } catch (error) {
      if (serial !== this.heatmapSerial) return;
      this.store.patch({ heatmapError: errorText(error) }, true);
    }
  }

  /**
   * The raster is a server response for one window at one processed frontier. Refresh it when the
   * playhead leaves the loaded window, or when processing has advanced. At most about once a second.
   */
  private maybeRefreshRaster(): void {
    const log = this.store.log;
    const state = this.store.getState();
    if (!state.manifest || !this.lastRasterWindow) return;
    if (this.clock() - this.lastRasterWall < RASTER_PLAYING_REFRESH_MS) return;
    const loaded = this.lastRasterWindow;
    const outside = log.playhead < loaded.t0 || log.playhead > loaded.t1;
    const advanced = log.processedUntil - this.lastRasterProcessed > RASTER_PROCESSED_STEP_S;
    const windowChanged =
      Math.abs(windowFor(state.manifest.duration_s, state.windowLengthS, log.playhead).t0 - loaded.t0) > 1e-9;
    if (outside || advanced || windowChanged) this.rasterThrottle.trigger();
  }

  /** Called from the 5 Hz sync: keeps the heatmap following the playhead without refetching every frame. */
  private followHeatmap(): void {
    const state = this.store.getState();
    if (!state.manifest) return;
    const playhead = this.store.log.playhead;
    if (this.lastHeatmapCenter === null || Math.abs(playhead - this.lastHeatmapCenter) > 0.05) {
      this.heatmapThrottle.trigger();
    }
  }

  private syncLive(): void {
    const log = this.store.log;
    if (this.disposed) return;
    this.followHeatmap();
    this.maybeRefreshRaster();
    const previous = this.store.getState().live;
    this.store.patch({
      live: {
        playhead: log.playhead,
        playing: log.playing,
        speed: log.speed,
        processedUntil: log.processedUntil,
        measuredRate: log.measuredRate,
        lateFrames: log.lateFrames,
        seqGaps: log.seqGaps,
        simGaps: log.simGaps,
        spikesTotal: log.spikesTotal,
        spikesDropped: log.spikesDropped,
        // Frames arriving again means playback is no longer waiting, whatever the last state message said.
        waitingReason: log.playing && log.lastArrivalMs !== null ? null : previous.waitingReason,
      },
    });
  }

  /** Current drawing playhead; for canvases and the 3D scene only. */
  drawnPlayhead(nowWallMs: number): number {
    return drawnPlayhead(this.store.log, nowWallMs);
  }

  // ---- settings -----------------------------------------------------------

  setViewMode(mode: ViewMode): void {
    this.store.patch({ viewMode: mode }, true);
  }

  setWindowLength(lengthS: number | null): void {
    this.store.patch({ windowLengthS: lengthS }, true);
    this.rasterThrottle.trigger();
  }

  setIsolatedRegion(region: string | null): void {
    this.store.patch({ isolatedRegion: region }, true);
  }

  setCameraPreset(preset: CameraPreset): void {
    const state = this.store.getState();
    this.store.patch({ cameraPreset: preset, cameraSerial: state.cameraSerial + 1 }, true);
  }

  setHeatmapView(view: "raw" | "filtered"): void {
    this.store.patch({ heatmapView: view }, true);
    this.lastHeatmapCenter = null;
    this.heatmapThrottle.trigger();
  }

  /** Wall clock in ms, as used for playhead interpolation. */
  wallNow(): number {
    return this.clock();
  }
}

export function errorText(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}
