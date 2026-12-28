# Brain Factory dashboard: streaming contract v1

The Python factory is the source of truth. The browser never computes a metric; it draws what the backend sends.
All positions sent for drawing are in **viewer millimetres**, mapped from Allen CCFv3 (ap, dv, ml) micrometres:

```
x = (ml - 5739) / 1000      right positive
y = -(dv - 3800) / 1000     dorsal up
z = (ap - 6600) / 1000      posterior positive
```

The probe frame (`probe_um`: x lateral, y axial, z away from the shank face) is used for every localization error.
A viewer position is a display transform; errors are computed in `probe_um` only.

## REST (prefix `/api/factory/v1`)

| Call | Body / query | Returns |
|---|---|---|
| `GET /options` | | `{priors:[{name,status,evidence}], probes, trajectories:{<priors>:[{name,regions}]}, behavior_modes, decay_models, detectors, localizers, limits:{max_duration_s,max_channels}, defaults:<Controls>}` |
| `POST /sessions` | `Controls` | `{session_id}`; starts generation in a worker thread. 422 on bad controls |
| `GET /sessions/{id}` | | `Status` |
| `GET /sessions/{id}/manifest` | | `Manifest` (409 until ground truth is ready) |
| `GET /sessions/{id}/timeline` | `bins` (<=2000) | `Timeline` for the whole session |
| `GET /sessions/{id}/raster` | `t0,t1,max_spikes` | `{t0,t1,spikes:{t:[],n:[]},detections:{k:[],t:[],ch:[],cls:[],n:[],est_um:[]},missed:{s:[],n:[],t:[]},total_spikes,shown_spikes,detections_total,missed_total}` (subsampling is stated by the two counts; `n` is the matched neuron or -1, `est_um` is probe-frame [x,y,z] or null; 409 when `t1` is past `final_until_s`) |
| `GET /sessions/{id}/neurons/{n}` | `t` | `NeuronDetail` |
| `GET /sessions/{id}/events/{k}` | | `EventDetail` (k = detection index) |
| `GET /sessions/{id}/missed/{s}` | | `EventDetail` with `cls:"fn"` (s = spike index) |
| `GET /sessions/{id}/heatmap` | `t0,t1,bins` (<=600), `view=raw\|filtered` | `{t0,t1,channels:[],y_um:[],bins,values_uv:[[ch][bin]],kind:"signed extreme per bin"}` |
| `GET /sessions/{id}/metrics` | `t1` optional | `Metrics` over `[0, min(t1, processed_until_s)]` |

```ts
Controls = { seed:int, duration_s:number, priors:string, probe:string, trajectory:string|null,
  density_scale, rate_scale, amplitude_scale, noise_scale, hash_scale, shared_gain, movement_gain: number,
  drift_um:number|null, drift_speed_um_per_s:number, dead_fraction:number|null,
  behavior_mode:string, decay_model:string|null, detector:string, localizer:string }   // all optional, defaults from /options; decay_model null = the model of the priors
Status = { session_id, state:"sampling"|"processing"|"ready"|"failed", message, processed_until_s, final_until_s, duration_s, error:string|null }
Manifest = { schema_version:1, session_id, seed, duration_s, sample_rate_hz, controls:Controls,
  factory_version, truth_sha256, priors:{name,status,version,digest,evidence:{group:label}},
  probe:{ kind, trajectory, provenance, sites:[{ch,xyz_um:[3],pos_mm:[3],region,status:"good"|"dead"|"noisy"}],
          segments:[{region,y_lo_um,y_hi_um}], tip_mm:[3], top_mm:[3], up_mm:[3] (unit vector of probe +y in viewer axes) },
  neurons:{ id:[], region:[], cls:[], xyz_um:[[3]], pos_mm:[[3]], base_rate_hz:[], amplitude_uv:[], snr:[] },
  regions:[{name, n_neurons, color}],
  drift:{t_s:[], mid_um:[]},         // displacement at mid-shank along probe +y
  labels:{ anatomy, priors, metrics, flashes }  // plain-language statements the UI must show verbatim
}
Timeline = { t:[], region_rates_hz:{region:[]}, latent:{name:[]}, behavior:{name:[]}, units:{name:string},
  trials:[{start,stim_on,first_move,feedback,end,side,contrast,choice,correct}], licks:[] }
NeuronDetail = { id, region, cls, xyz_um, ccf_um, base_rate_hz, amplitude_uv, snr, rate_now_hz, rate_window_s,
  recent_spikes_s:[], n_spikes, n_detected, columns:{name:value} }
EventDetail = { index, cls:"tp"|"fp"|"fn", t_s, sample, peak_channel, score_sigma|null, neuron_id|null, region|null,
  truth_xyz_um|null, estimate_xyz_um|null, error_um|null, null_estimate_xyz_um|null, amplitude_uv, snr|null,
  snippet:{ fs, t0_ms, channels:[], y_um:[], uv:[[sample][channel]], baseline_subtracted:true },
  footprint_uv:[], reason:string }
Metrics = { t0, t1, reference:"simulator ground truth", detector:{name, note, n_true, n_detected, tp, fp, fn, precision, recall, f1,
     chance_f1|null, recall_by_snr:[{lo,hi|null,n,recall}]},
  localization:{ method, baseline_subtracted:true, n, median_um, p90_um, null_control:{n, median_um, spread_um}, spread_um,
     without_baseline:{median_um}, peak_channel_baseline:{median_um}, claim:string },
  decoder:{ available, reason|null, claim, results:{name:{score, chance, unit}} } }
```

`localization.null_control.median_um` is the distance from an estimate made in a spike-free window (same channel,
same method) to the truth of the paired detection, so it is directly comparable with `median_um`.
`localization.spread_um` is the scatter of estimates within a neuron; it is consistency, not accuracy.

## WebSocket `/api/factory/v1/stream?session=<id>`

Client to server: `{type:"play"}`, `{type:"pause"}`, `{type:"seek",t}`, `{type:"speed",value}` (0.01–4, simulated seconds per wall second),
`{type:"step",dt}`, `{type:"ack",seq}`.

Server to client:

```ts
{type:"hello", v:1, session_id, duration_s, t, speed, playing}
{type:"frame", v:1, seq, t0, t1, wall_ms,          // simulation interval [t0, t1) covered by this frame
  spikes:{ i:[spike index], n:[neuron id], t:[], },
  detections:{ k:[index], t:[], ch:[], cls:["tp"|"fp"], n:[neuron id or -1], est_mm:[[3]|null] },
  missed:{ s:[spike index], n:[] , t:[] },
  spikes_total:int, spikes_dropped:int,           // > 0 when more than max_spikes_per_frame (400); region_rates stay exact
  region_rates_hz:{region:number}, rate_window_s:number,
  latent:{name:number}, behavior:{name:number}, drift_um:number, processed_until_s, playing, speed }
{type:"state", playing, speed, t, reason}          // after any control, and when playback waits for the processing frontier
{type:"error", message}
```

Rules

* 30 frames per second at most. One frame batches everything in its interval.
* At most 4 unacknowledged frames. When the client is slower, the server advances the clock and merges intervals;
  it never queues without bound. `late_frames` is counted by the client as gaps in wall time, not in `seq`.
* `seek` changes only the playhead. Ground truth, detections and metrics never depend on playback.
* The manifest and timelines are ready when processing starts, so the scene does not wait for the trace. The
  raster is requested only up to `final_until_s`, where every match is final.
* **Truth** shows generated neurons, spikes and behaviour. **Detector sees** shows detections, estimates, the
  trace and behaviour, without outcomes, neurons or latent state (atlas region bands stay, since they come from the
  probe placement; the header always scores against truth). **Compare** shows both, with matched, false and missed events.
* Playback cannot pass `processed_until_s`; it waits and says so (`reason:"waiting for processing"`).
* Reconnecting starts a new clock at the time the client asks for with `seek`.
