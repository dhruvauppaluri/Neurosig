// Plain external store. React subscribes through useSyncExternalStore. Notifications are throttled so React
// re-renders at most about 5 times per second, except for immediate patches (selection, errors, status).
import type {
  ConnectionState,
  EventDetail,
  HeatmapPayload,
  Manifest,
  Metrics,
  NeuronDetail,
  Options,
  RasterPayload,
  Status,
  Timeline,
  ViewMode,
} from "./types.ts";
import type { RegionMeta } from "./client.ts";
import { createFrameLog, type FrameLog } from "./frameLog.ts";
import type { CameraPreset } from "./viewer.ts";

export const NOTIFY_INTERVAL_MS = 200;

export interface LiveSummary {
  playhead: number;
  playing: boolean;
  speed: number;
  processedUntil: number;
  measuredRate: number | null;
  lateFrames: number;
  seqGaps: number;
  simGaps: number;
  spikesTotal: number;
  spikesDropped: number;
  waitingReason: string | null;
}

export interface Selection {
  kind: "neuron" | "detection" | "missed";
  id: number;
}

export interface FactoryState {
  options: Options | null;
  regionMeta: RegionMeta | null;
  optionsError: string | null;
  sessionId: string | null;
  seed: number | null;
  status: Status | null;
  manifest: Manifest | null;
  timeline: Timeline | null;
  metrics: Metrics | null;
  raster: RasterPayload | null;
  heatmap: HeatmapPayload | null;
  heatmapError: string | null;
  priorsName: string | null;
  generating: boolean;
  generationError: string | null;
  apiError: string | null;
  connection: ConnectionState;
  connectionDetail: string | null;
  restLatencyMs: number | null;
  live: LiveSummary;
  selection: Selection | null;
  neuronDetail: NeuronDetail | null;
  eventDetail: EventDetail | null;
  detailError: string | null;
  viewMode: ViewMode;
  windowLengthS: number | null;
  isolatedRegion: string | null;
  exaggerate: boolean;
  showOtherRegions: boolean;
  tintByRate: boolean;
  cameraPreset: CameraPreset;
  cameraSerial: number;
  visibleBehavior: string[];
  heatmapView: "raw" | "filtered";
  webglOk: boolean;
  colorBy: "region" | "class";
  /** null until probed; false when the anatomy file is missing. */
  modelAvailable: boolean | null;
  modelError: string | null;
}

export function initialLive(): LiveSummary {
  return {
    playhead: 0,
    playing: false,
    speed: 1,
    processedUntil: 0,
    measuredRate: null,
    lateFrames: 0,
    seqGaps: 0,
    simGaps: 0,
    spikesTotal: 0,
    spikesDropped: 0,
    waitingReason: null,
  };
}

export function initialState(): FactoryState {
  return {
    options: null,
    regionMeta: null,
    optionsError: null,
    sessionId: null,
    seed: null,
    status: null,
    manifest: null,
    timeline: null,
    metrics: null,
    raster: null,
    heatmap: null,
    heatmapError: null,
    priorsName: null,
    generating: false,
    generationError: null,
    apiError: null,
    connection: "idle",
    connectionDetail: null,
    restLatencyMs: null,
    live: initialLive(),
    selection: null,
    neuronDetail: null,
    eventDetail: null,
    detailError: null,
    viewMode: "compare",
    windowLengthS: null,
    isolatedRegion: null,
    exaggerate: false,
    showOtherRegions: false,
    tintByRate: false,
    cameraPreset: "whole",
    cameraSerial: 0,
    visibleBehavior: ["stimulus", "choice", "wheel", "licks"],
    heatmapView: "filtered",
    webglOk: true,
    colorBy: "region",
    modelAvailable: null,
    modelError: null,
  };
}

type Listener = () => void;

export class FactoryStore {
  /** Mutable high-rate data. Read in animation frames, never subscribed to. */
  readonly log: FrameLog = createFrameLog();
  private state: FactoryState = initialState();
  private readonly listeners = new Set<Listener>();
  private timer: ReturnType<typeof setTimeout> | null = null;

  getState(): FactoryState {
    return this.state;
  }

  subscribe(listener: Listener): () => void {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  }

  /** Immediate patches notify now. Everything else is coalesced to NOTIFY_INTERVAL_MS. */
  patch(partial: Partial<FactoryState>, immediate = false): void {
    this.state = { ...this.state, ...partial };
    if (immediate) {
      this.flush();
      return;
    }
    if (this.timer === null) {
      this.timer = setTimeout(() => this.flush(), NOTIFY_INTERVAL_MS);
    }
  }

  /** Clears the pending notification. Subscriptions belong to React and are removed by it. */
  dispose(): void {
    if (this.timer !== null) clearTimeout(this.timer);
    this.timer = null;
  }

  private flush(): void {
    if (this.timer !== null) clearTimeout(this.timer);
    this.timer = null;
    for (const listener of this.listeners) listener();
  }
}
