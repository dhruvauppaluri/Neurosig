// REST and WebSocket access for /api/factory/v1. No metric is computed here.
import type {
  ClientMessage,
  ConnectionState,
  Controls,
  EventDetail,
  HeatmapPayload,
  Manifest,
  Metrics,
  NeuronDetail,
  Options,
  RasterPayload,
  ServerMessage,
  Status,
  Timeline,
} from "./types";

export const API_BASE = "/api/factory/v1";
const BACKOFF_BASE_MS = 500;
const BACKOFF_MAX_MS = 8000;

export class ApiError extends Error {
  readonly status: number;

  constructor(status: number, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

function detailMessage(body: unknown, fallback: string): string {
  if (body && typeof body === "object" && "detail" in body) {
    const detail = (body as { detail: unknown }).detail;
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail)) {
      return detail
        .map((item) => (item && typeof item === "object" && "msg" in item ? String((item as { msg: unknown }).msg) : ""))
        .filter(Boolean)
        .join("; ") || fallback;
    }
  }
  return fallback;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, init);
  if (!response.ok) {
    let body: unknown = null;
    try {
      body = await response.json();
    } catch {
      body = null;
    }
    throw new ApiError(response.status, detailMessage(body, `${response.status} ${response.statusText}`.trim()));
  }
  return (await response.json()) as T;
}

function query(params: Record<string, number | string | undefined>): string {
  const pairs = Object.entries(params)
    .filter((entry): entry is [string, number | string] => entry[1] !== undefined)
    .map(([key, value]) => `${key}=${encodeURIComponent(String(value))}`);
  return pairs.length ? `?${pairs.join("&")}` : "";
}

export const api = {
  getOptions: (): Promise<Options> => request<Options>("/options"),
  createSession: (controls: Controls): Promise<{ session_id: string }> =>
    request<{ session_id: string }>("/sessions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(controls),
    }),
  getStatus: (id: string): Promise<Status> => request<Status>(`/sessions/${id}`),
  getManifest: (id: string): Promise<Manifest> => request<Manifest>(`/sessions/${id}/manifest`),
  getTimeline: (id: string, bins = 2000): Promise<Timeline> =>
    request<Timeline>(`/sessions/${id}/timeline${query({ bins })}`),
  getRaster: (id: string, t0: number, t1: number, maxSpikes = 20000): Promise<RasterPayload> =>
    request<RasterPayload>(`/sessions/${id}/raster${query({ t0, t1, max_spikes: maxSpikes })}`),
  getNeuron: (id: string, neuron: number, t: number): Promise<NeuronDetail> =>
    request<NeuronDetail>(`/sessions/${id}/neurons/${neuron}${query({ t })}`),
  getEvent: (id: string, index: number): Promise<EventDetail> => request<EventDetail>(`/sessions/${id}/events/${index}`),
  getMissed: (id: string, spikeIndex: number): Promise<EventDetail> =>
    request<EventDetail>(`/sessions/${id}/missed/${spikeIndex}`),
  getHeatmap: (id: string, t0: number, t1: number, bins: number, view: "raw" | "filtered"): Promise<HeatmapPayload> =>
    request<HeatmapPayload>(`/sessions/${id}/heatmap${query({ t0, t1, bins, view })}`),
  getMetrics: (id: string, t1?: number): Promise<Metrics> => request<Metrics>(`/sessions/${id}/metrics${query({ t1 })}`),
};

export interface RegionMeta {
  regions: { acronym: string; name: string; color_hex: string; center_mm: [number, number, number] }[];
}

/** Static region metadata for the anatomy model. Returns null when the file is missing. */
export async function loadRegionMeta(): Promise<RegionMeta | null> {
  try {
    const response = await fetch("/models/mouse-ccf.json");
    if (!response.ok) return null;
    return (await response.json()) as RegionMeta;
  } catch {
    return null;
  }
}

/**
 * Whether the anatomy model is really there. A missing file can come back as the app's HTML fallback with status 200,
 * so the content type is checked too. If HEAD is refused, the model is assumed present and load errors are caught.
 */
export async function probeModel(url: string): Promise<boolean> {
  try {
    const response = await fetch(url, { method: "HEAD" });
    if (response.status === 405) return true;
    const type = response.headers.get("content-type") ?? "";
    return response.ok && !type.includes("text/html");
  } catch {
    return false;
  }
}

export function streamUrl(sessionId: string, protocol: string, host: string): string {
  const scheme = protocol === "https:" ? "wss" : "ws";
  return `${scheme}://${host}${API_BASE}/stream?session=${encodeURIComponent(sessionId)}`;
}

/** Exponential backoff: 500 ms, 1 s, 2 s, ... capped at 8 s. */
export function backoffDelayMs(attempt: number): number {
  const safe = Math.max(0, Math.floor(attempt));
  return Math.min(BACKOFF_MAX_MS, BACKOFF_BASE_MS * 2 ** Math.min(safe, 10));
}

export interface ResumePoint {
  t: number;
  speed: number;
  playing: boolean;
}

export interface StreamHandlers {
  onMessage: (message: ServerMessage, arrivalWallMs: number) => void;
  onConnection: (state: ConnectionState, detail: string | null) => void;
  /** Read on every successful reconnect, so the clock resumes where the user was. */
  getResume: () => ResumePoint;
}

function defaultSocket(url: string): WebSocket {
  return new WebSocket(url);
}

/** Reconnecting WebSocket client. Acknowledges every frame and resumes with seek/speed/play after a reconnect. */
export class FactoryStream {
  private socket: WebSocket | null = null;
  private attempt = 0;
  private timer: ReturnType<typeof setTimeout> | null = null;
  private closedByUser = false;
  private hasOpened = false;
  private readonly sessionId: string;
  private readonly handlers: StreamHandlers;
  private readonly makeSocket: (url: string) => WebSocket;

  constructor(sessionId: string, handlers: StreamHandlers, makeSocket: (url: string) => WebSocket = defaultSocket) {
    this.sessionId = sessionId;
    this.handlers = handlers;
    this.makeSocket = makeSocket;
  }

  connect(): void {
    this.closedByUser = false;
    this.open(this.hasOpened ? "reconnecting" : "connecting");
  }

  send(message: ClientMessage): void {
    if (this.socket && this.socket.readyState === WebSocket.OPEN) {
      this.socket.send(JSON.stringify(message));
    }
  }

  close(): void {
    this.closedByUser = true;
    if (this.timer !== null) clearTimeout(this.timer);
    this.timer = null;
    this.socket?.close();
    this.socket = null;
    this.handlers.onConnection("closed", null);
  }

  private open(state: ConnectionState): void {
    this.handlers.onConnection(state, null);
    const url = streamUrl(this.sessionId, window.location.protocol, window.location.host);
    const socket = this.makeSocket(url);
    this.socket = socket;
    socket.onopen = () => {
      this.attempt = 0;
      this.hasOpened = true;
      this.handlers.onConnection("open", null);
      if (state === "reconnecting") this.resume();
    };
    socket.onmessage = (event: MessageEvent<string>) => {
      let message: ServerMessage;
      try {
        message = JSON.parse(event.data) as ServerMessage;
      } catch {
        this.handlers.onConnection("open", "Dropped a malformed stream message");
        return;
      }
      this.handlers.onMessage(message, performance.now());
      if (message.type === "frame") this.send({ type: "ack", seq: message.seq });
    };
    socket.onclose = () => {
      if (this.closedByUser || this.socket !== socket) return;
      this.socket = null;
      this.scheduleReconnect();
    };
    socket.onerror = () => {
      this.handlers.onConnection(this.hasOpened ? "reconnecting" : "connecting", "Stream error; retrying");
    };
  }

  private resume(): void {
    const point = this.handlers.getResume();
    this.send({ type: "seek", t: point.t });
    this.send({ type: "speed", value: point.speed });
    this.send({ type: point.playing ? "play" : "pause" });
  }

  private scheduleReconnect(): void {
    const delay = backoffDelayMs(this.attempt);
    this.attempt += 1;
    this.handlers.onConnection("reconnecting", `Reconnecting in ${Math.round(delay / 100) / 10} s`);
    this.timer = setTimeout(() => {
      this.timer = null;
      if (!this.closedByUser) this.open("reconnecting");
    }, delay);
  }
}
