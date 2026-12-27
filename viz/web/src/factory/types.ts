// Contract types for /api/factory/v1 (docs/brain-factory-stream.md, streaming contract v1).
// Positions are viewer millimetres unless a field says otherwise (`_um` = micrometres).

export type Vec3 = [number, number, number];
export type ViewMode = "truth" | "detector" | "compare";
export type SessionState = "sampling" | "processing" | "ready" | "failed";
export type ConnectionState = "idle" | "connecting" | "open" | "reconnecting" | "closed";
export type EventClass = "tp" | "fp" | "fn";

export interface PriorOption {
  name: string;
  status: string;
  /** Group label to evidence label, e.g. { rates: "measured", background: "placeholder" }. */
  evidence: Record<string, string> | string;
}

export interface TrajectoryOption {
  name: string;
  regions: string[];
}

export interface Controls {
  seed: number;
  duration_s: number;
  priors: string;
  probe: string;
  trajectory: string | null;
  density_scale: number;
  rate_scale: number;
  amplitude_scale: number;
  noise_scale: number;
  hash_scale: number;
  shared_gain: number;
  movement_gain: number;
  drift_um: number | null;
  drift_speed_um_per_s: number;
  dead_fraction: number | null;
  behavior_mode: string;
  /** null means "use the decay model the chosen priors were fitted with". */
  decay_model: string | null;
  detector: string;
  localizer: string;
}

export interface Options {
  priors: PriorOption[];
  probes: string[];
  trajectories: Record<string, TrajectoryOption[]>;
  behavior_modes: string[];
  decay_models: string[];
  detectors: string[];
  localizers: string[];
  limits: { max_duration_s: number; max_channels: number };
  defaults: Controls;
}

export interface Status {
  session_id: string;
  state: SessionState;
  message: string;
  /** Matches are final up to here; it trails processed_until_s until the session is ready. */
  final_until_s: number;
  processed_until_s: number;
  duration_s: number;
  error: string | null;
}

export interface ProbeSite {
  ch: number;
  xyz_um: Vec3;
  pos_mm: Vec3;
  region: string;
  status: "good" | "dead" | "noisy";
}

export interface Manifest {
  schema_version: number;
  session_id: string;
  seed: number;
  duration_s: number;
  sample_rate_hz: number;
  controls: Controls;
  factory_version: string;
  truth_sha256: string;
  priors: {
    name: string;
    status: string;
    version: string;
    digest: string;
    evidence: Record<string, string>;
  };
  probe: {
    kind: string;
    trajectory: string;
    provenance: string;
    sites: ProbeSite[];
    segments: { region: string; y_lo_um: number; y_hi_um: number }[];
    tip_mm: Vec3;
    top_mm: Vec3;
    up_mm: Vec3;
  };
  neurons: {
    id: number[];
    region: string[];
    cls: string[];
    xyz_um: Vec3[];
    pos_mm: Vec3[];
    base_rate_hz: number[];
    amplitude_uv: number[];
    snr: number[];
  };
  regions: { name: string; n_neurons: number; color: string }[];
  drift: { t_s: number[]; mid_um: number[] };
  labels: { anatomy: string; priors: string; metrics: string; flashes: string };
}

export interface Timeline {
  t: number[];
  region_rates_hz: Record<string, number[]>;
  latent: Record<string, number[]>;
  behavior: Record<string, number[]>;
  units: Record<string, string>;
  trials: {
    start: number;
    stim_on: number;
    first_move: number | null;
    feedback: number;
    end: number;
    side: string;
    contrast: number;
    choice: string;
    correct: boolean;
  }[];
  licks: number[];
}

export interface RasterSpikes {
  t: number[];
  n: number[];
}

export interface RasterDetections {
  t: number[];
  ch: number[];
  cls: ("tp" | "fp")[];
  /** Detection index; opens GET events/{k}. */
  k: number[];
  /** Matched neuron id, -1 for a false positive. */
  n: number[];
  /** Localization estimate in the probe frame, null when the event was not localized. */
  est_um: (Vec3 | null)[];
}

export interface RasterMissed {
  s: number[];
  n: number[];
  t: number[];
}

export interface RasterPayload {
  t0: number;
  t1: number;
  spikes: RasterSpikes;
  detections: RasterDetections;
  missed: RasterMissed;
  total_spikes: number;
  shown_spikes: number;
  missed_total: number;
  detections_total: number;
  detections_shown: number;
}

export interface NeuronDetail {
  id: number;
  region: string;
  cls: string;
  xyz_um: Vec3;
  ccf_um: Vec3;
  base_rate_hz: number;
  amplitude_uv: number;
  snr: number;
  rate_now_hz: number;
  rate_window_s: number;
  recent_spikes_s: number[];
  n_spikes: number;
  n_detected: number;
  columns: Record<string, number | string | null>;
}

export interface EventDetail {
  index: number;
  cls: EventClass;
  t_s: number;
  sample: number;
  peak_channel: number;
  score_sigma: number | null;
  neuron_id: number | null;
  region: string | null;
  truth_xyz_um: Vec3 | null;
  estimate_xyz_um: Vec3 | null;
  error_um: number | null;
  null_estimate_xyz_um: Vec3 | null;
  amplitude_uv: number;
  snr: number | null;
  snippet: {
    fs: number;
    t0_ms: number;
    channels: number[];
    y_um: number[];
    uv: number[][];
    baseline_subtracted: boolean;
  };
  footprint_uv: number[];
  reason: string;
}

export interface HeatmapPayload {
  t0: number;
  t1: number;
  channels: number[];
  y_um: number[];
  bins: number;
  values_uv: number[][];
  kind: string;
}

export interface DecoderResult {
  score: number;
  chance: number;
  unit: string;
}

export interface Metrics {
  t0: number;
  t1: number;
  reference: string;
  detector: {
    name: string;
    note: string;
    n_true: number;
    n_detected: number;
    tp: number;
    fp: number;
    fn: number;
    precision: number | null;
    recall: number | null;
    f1: number | null;
    chance_f1: number | null;
    recall_by_snr: { lo: number; hi: number | null; n: number; recall: number | null }[];
  };
  localization: {
    method: string;
    baseline_subtracted: boolean;
    n: number;
    median_um: number | null;
    p90_um: number | null;
    null_control: { n: number; median_um: number | null; spread_um: number | null };
    spread_um: number | null;
    without_baseline: { median_um: number | null };
    peak_channel_baseline: { median_um: number | null };
    claim: string;
  };
  decoder: {
    available: boolean;
    reason: string | null;
    claim: string;
    results: Record<string, DecoderResult>;
  };
}

// ---- Streaming -----------------------------------------------------------

export interface SpikeFrame {
  i: number[];
  n: number[];
  t: number[];
}

export interface DetectionFrame {
  k: number[];
  t: number[];
  ch: number[];
  cls: ("tp" | "fp")[];
  n: number[];
  est_mm: (Vec3 | null)[];
}

export interface MissedFrame {
  s: number[];
  n: number[];
  t: number[];
}

export interface FrameMessage {
  type: "frame";
  v: 1;
  seq: number;
  t0: number;
  t1: number;
  wall_ms: number;
  spikes: SpikeFrame;
  detections: DetectionFrame;
  missed: MissedFrame;
  spikes_total: number;
  spikes_dropped: number;
  region_rates_hz: Record<string, number>;
  rate_window_s: number;
  latent: Record<string, number>;
  behavior: Record<string, number>;
  drift_um: number;
  processed_until_s: number;
  playing: boolean;
  speed: number;
}

export interface HelloMessage {
  type: "hello";
  v: 1;
  session_id: string;
  duration_s: number;
  t: number;
  speed: number;
  playing: boolean;
}

export interface StateMessage {
  type: "state";
  playing: boolean;
  speed: number;
  t: number;
  reason: string | null;
}

export interface ErrorMessage {
  type: "error";
  message: string;
}

export type ServerMessage = HelloMessage | FrameMessage | StateMessage | ErrorMessage;

export type ClientMessage =
  | { type: "play" }
  | { type: "pause" }
  | { type: "seek"; t: number }
  | { type: "speed"; value: number }
  | { type: "step"; dt: number }
  | { type: "ack"; seq: number };
