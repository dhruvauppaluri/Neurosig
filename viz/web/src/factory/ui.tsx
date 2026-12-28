import type { ReactNode } from "react";

export function Field({ label, htmlFor, children, hint }: { label: string; htmlFor?: string; children: ReactNode; hint?: string }) {
  return (
    <div className="fx-field">
      <label className="fx-label" htmlFor={htmlFor}>
        {label}
      </label>
      {children}
      {hint ? <div className="fx-hint">{hint}</div> : null}
    </div>
  );
}

export function Slider({
  id,
  label,
  min,
  max,
  step,
  value,
  onChange,
  digits = 2,
  unit = "",
  disabled = false,
}: {
  id: string;
  label: string;
  min: number;
  max: number;
  step: number;
  value: number;
  onChange: (value: number) => void;
  digits?: number;
  unit?: string;
  disabled?: boolean;
}) {
  return (
    <div className="fx-slider">
      <div className="fx-slider-head">
        <label htmlFor={id} className="fx-label">
          {label}
        </label>
        <span className="fx-num">
          {value.toFixed(digits)}
          {unit ? ` ${unit}` : ""}
        </span>
      </div>
      <input
        id={id}
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        disabled={disabled}
        onChange={(event) => onChange(Number(event.target.value))}
      />
    </div>
  );
}

export function Segmented<T extends string | number | null>({
  label,
  options,
  value,
  onChange,
}: {
  label: string;
  options: { value: T; label: string }[];
  value: T;
  onChange: (value: T) => void;
}) {
  return (
    <div className="fx-segmented" role="group" aria-label={label}>
      {options.map((option) => (
        <button
          key={String(option.value)}
          type="button"
          aria-pressed={option.value === value}
          className={option.value === value ? "is-on" : ""}
          onClick={() => onChange(option.value)}
        >
          {option.label}
        </button>
      ))}
    </div>
  );
}

export function Check({
  id,
  label,
  checked,
  onChange,
}: {
  id: string;
  label: string;
  checked: boolean;
  onChange: (checked: boolean) => void;
}) {
  return (
    <div className="fx-check">
      <input id={id} type="checkbox" checked={checked} onChange={(event) => onChange(event.target.checked)} />
      <label htmlFor={id}>{label}</label>
    </div>
  );
}

export function Metric({ label, value, title, tone }: { label: string; value: string; title?: string; tone?: "warn" }) {
  return (
    <div className={`fx-metric${tone === "warn" ? " is-warn" : ""}`} title={title}>
      <span className="fx-metric-label">{label}</span>
      <span className="fx-metric-value">{value}</span>
    </div>
  );
}

export function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="fx-section">
      <h2 className="fx-h2">{title}</h2>
      {children}
    </section>
  );
}

export function KeyValue({ rows }: { rows: [string, string][] }) {
  return (
    <dl className="fx-kv">
      {rows.map(([key, value]) => (
        <div key={key} className="fx-kv-row">
          <dt>{key}</dt>
          <dd>{value}</dd>
        </div>
      ))}
    </dl>
  );
}
