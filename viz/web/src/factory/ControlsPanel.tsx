import { useEffect, useState } from "react";
import { useController, useFactory } from "./hooks.ts";
import { Check, Field, KeyValue, Section, Slider } from "./ui.tsx";
import type { Controls } from "./types.ts";
import { evidenceSummary, fmtNumber } from "./format.ts";

export function ControlsPanel() {
  const controller = useController();
  const options = useFactory((s) => s.options);
  const optionsError = useFactory((s) => s.optionsError);
  const generating = useFactory((s) => s.generating);
  const status = useFactory((s) => s.status);
  const generationError = useFactory((s) => s.generationError);
  const manifest = useFactory((s) => s.manifest);
  const [draft, setDraft] = useState<Controls | null>(null);

  useEffect(() => {
    if (options && draft === null) setDraft(options.defaults);
  }, [options, draft]);

  if (optionsError) {
    return (
      <aside className="fx-panel fx-controls" aria-label="Session controls">
        <p className="fx-error" role="alert">Could not load options from the factory server: {optionsError}</p>
      </aside>
    );
  }
  if (!options || !draft) {
    return (
      <aside className="fx-panel fx-controls" aria-label="Session controls">
        <p className="fx-muted">Loading options</p>
      </aside>
    );
  }

  const set = <K extends keyof Controls>(key: K, value: Controls[K]) => setDraft({ ...draft, [key]: value });
  const trajectories = options.trajectories[draft.priors] ?? [];
  const trajectoryValue = draft.trajectory ?? "";
  const priorsBlurb = options.priors.find((p) => p.name === draft.priors);
  const progress = status ? Math.min(1, status.processed_until_s / Math.max(1e-9, status.duration_s)) : 0;
  const stateLabel = status?.state ?? (generating ? "sampling" : "");
  const durationTooLong = draft.duration_s > options.limits.max_duration_s;

  const randomise = (): void => set("seed", Math.floor(Math.random() * 2147483647));

  return (
    <aside className="fx-panel fx-controls" aria-label="Session controls">
      <Section title="Session">
        <Field label="Seed" htmlFor="fx-seed">
          <div className="fx-row">
            <input
              id="fx-seed"
              type="number"
              min={0}
              step={1}
              value={draft.seed}
              onChange={(event) => set("seed", Math.max(0, Math.floor(Number(event.target.value) || 0)))}
            />
            <button type="button" onClick={randomise} aria-label="Randomise seed">
              Randomise
            </button>
          </div>
        </Field>
        <Field label="Duration (s)" htmlFor="fx-duration" hint={`Up to ${options.limits.max_duration_s} s`}>
          <input
            id="fx-duration"
            type="number"
            min={1}
            max={options.limits.max_duration_s}
            step={1}
            value={draft.duration_s}
            onChange={(event) => set("duration_s", Number(event.target.value))}
          />
        </Field>
        <Field label="Priors" htmlFor="fx-priors" hint={evidenceSummary(priorsBlurb?.evidence) || undefined}>
          <select
            id="fx-priors"
            value={draft.priors}
            onChange={(event) => {
              const priors = event.target.value;
              setDraft({ ...draft, priors, trajectory: null });
            }}
          >
            {options.priors.map((p) => (
              <option key={p.name} value={p.name}>
                {p.name} ({p.status})
              </option>
            ))}
          </select>
        </Field>
        <Field label="Probe" htmlFor="fx-probe">
          <select id="fx-probe" value={draft.probe} onChange={(event) => set("probe", event.target.value)}>
            {options.probes.map((p) => (
              <option key={p} value={p}>
                {p}
              </option>
            ))}
          </select>
        </Field>
        <Field label="Trajectory" htmlFor="fx-trajectory">
          <select
            id="fx-trajectory"
            value={trajectoryValue}
            onChange={(event) => set("trajectory", event.target.value === "" ? null : event.target.value)}
          >
            <option value="">from priors</option>
            {trajectories.map((t) => (
              <option key={t.name} value={t.name}>
                {t.name}: {t.regions.join(", ")}
              </option>
            ))}
          </select>
        </Field>
      </Section>

      <Section title="Population and probe">
        <Slider id="fx-density" label="Density" min={0.25} max={2} step={0.05} value={draft.density_scale} onChange={(v) => set("density_scale", v)} />
        <Slider id="fx-rate" label="Firing rate" min={0.25} max={3} step={0.05} value={draft.rate_scale} onChange={(v) => set("rate_scale", v)} />
        <Slider id="fx-amp" label="Amplitude (SNR)" min={0.25} max={3} step={0.05} value={draft.amplitude_scale} onChange={(v) => set("amplitude_scale", v)} />
        <Slider id="fx-noise" label="Noise" min={0} max={3} step={0.05} value={draft.noise_scale} onChange={(v) => set("noise_scale", v)} />
        <Slider id="fx-bg" label="Background units" min={0} max={3} step={0.05} value={draft.hash_scale} onChange={(v) => set("hash_scale", v)} />
        <Slider id="fx-shared" label="Shared drive" min={0} max={3} step={0.05} value={draft.shared_gain} onChange={(v) => set("shared_gain", v)} />
        <Check
          id="fx-drift-auto"
          label="Drift from priors"
          checked={draft.drift_um === null}
          onChange={(auto) => set("drift_um", auto ? null : 10)}
        />
        <Slider
          id="fx-drift"
          label="Drift RMS"
          min={0}
          max={60}
          step={1}
          digits={0}
          unit="µm"
          value={draft.drift_um ?? 0}
          disabled={draft.drift_um === null}
          onChange={(v) => set("drift_um", v)}
        />
        <Slider id="fx-drift-speed" label="Drift speed" min={-5} max={5} step={0.05} unit="µm/s" value={draft.drift_speed_um_per_s} onChange={(v) => set("drift_speed_um_per_s", v)} />
        <Check
          id="fx-dead-auto"
          label="Dead sites from priors"
          checked={draft.dead_fraction === null}
          onChange={(auto) => set("dead_fraction", auto ? null : 0.05)}
        />
        <Slider
          id="fx-dead"
          label="Dead fraction"
          min={0}
          max={0.5}
          step={0.01}
          value={draft.dead_fraction ?? 0}
          disabled={draft.dead_fraction === null}
          onChange={(v) => set("dead_fraction", v)}
        />
      </Section>

      <Section title="Behaviour, decay and detection">
        <Field label="Behaviour mode" htmlFor="fx-behavior">
          <select id="fx-behavior" value={draft.behavior_mode} onChange={(event) => set("behavior_mode", event.target.value)}>
            {options.behavior_modes.map((m) => (
              <option key={m} value={m}>{m}</option>
            ))}
          </select>
        </Field>
        <Field label="Decay model" htmlFor="fx-decay" hint="From priors uses the model the priors were fitted with.">
          <select
            id="fx-decay"
            value={draft.decay_model ?? ""}
            onChange={(event) => set("decay_model", event.target.value === "" ? null : event.target.value)}
          >
            <option value="">from priors</option>
            {options.decay_models.map((m) => (
              <option key={m} value={m}>{m}</option>
            ))}
          </select>
        </Field>
        <Field label="Detector" htmlFor="fx-detector">
          <select id="fx-detector" value={draft.detector} onChange={(event) => set("detector", event.target.value)}>
            {options.detectors.map((m) => (
              <option key={m} value={m}>{m}</option>
            ))}
          </select>
        </Field>
        <Field label="Localizer" htmlFor="fx-localizer">
          <select id="fx-localizer" value={draft.localizer} onChange={(event) => set("localizer", event.target.value)}>
            {options.localizers.map((m) => (
              <option key={m} value={m}>{m}</option>
            ))}
          </select>
        </Field>
      </Section>

      <Section title="Generate">
        <button
          type="button"
          className="fx-primary"
          disabled={generating || durationTooLong}
          onClick={() => void controller.generate(draft)}
        >
          {generating ? "Generating" : "Generate session"}
        </button>
        {durationTooLong ? <p className="fx-error">Duration exceeds the server limit.</p> : null}
        {generating || status ? (
          <div className="fx-progress" aria-live="polite">
            <div className="fx-progress-head">
              <span>{stateLabel}</span>
              <span className="fx-num">
                {status ? `${fmtNumber(status.processed_until_s, 2)} / ${fmtNumber(status.duration_s, 2)} s` : ""}
              </span>
            </div>
            <div className="fx-bar" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(progress * 100)}>
              <span style={{ width: `${Math.round(progress * 100)}%` }} />
            </div>
            {status?.message && status.message !== status.state ? <div className="fx-muted">{status.message}</div> : null}
          </div>
        ) : null}
        {generationError ? (
          <p className="fx-error" role="alert">{generationError}</p>
        ) : null}
      </Section>

      <Section title="About this view">
        {manifest ? (
          <>
            {(["anatomy", "priors", "metrics", "flashes"] as const).map((key) => (
              <p key={key} className="fx-about">
                {manifest.labels[key]}
              </p>
            ))}
            <p className="fx-about">The probe line continues past the recorded sites; only the sites record.</p>
          </>
        ) : (
          <p className="fx-muted">Labels from the session manifest appear once the session is ready.</p>
        )}
      </Section>
    </aside>
  );
}
