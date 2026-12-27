// Shape + colour key. Every semantic colour appears here with its shape, so colour is never the only cue.
export function Legend({ compact = false }: { compact?: boolean }) {
  return (
    <ul className={`fx-legend${compact ? " is-compact" : ""}`} aria-label="Legend">
      <li>
        <svg width="12" height="12" aria-hidden="true"><circle cx="6" cy="6" r="4.5" fill="#f5f7f8" /></svg>
        Ground truth neuron
      </li>
      <li>
        <svg width="12" height="12" aria-hidden="true"><path d="M6 1 L11 6 L6 11 L1 6 Z" fill="#3fc1b0" /></svg>
        Detector event, TP
      </li>
      <li>
        <svg width="12" height="12" aria-hidden="true"><path d="M6 1 L11 6 L6 11 L1 6 Z" fill="#f0823a" /></svg>
        Detector event, FP
      </li>
      <li>
        <svg width="12" height="12" aria-hidden="true"><circle cx="6" cy="6" r="4" fill="none" stroke="#d64fb4" strokeWidth="1.8" /></svg>
        Missed spike (FN)
      </li>
      <li>
        <svg width="12" height="12" aria-hidden="true"><path d="M6 1 L11 10.5 L1 10.5 Z" fill="#f2d54e" /></svg>
        Localization estimate
      </li>
      <li>
        <svg width="12" height="12" aria-hidden="true"><path d="M1 11 L11 1" stroke="#d5dde3" strokeWidth="1" /></svg>
        Error, truth to estimate
      </li>
      <li>
        <svg width="12" height="12" aria-hidden="true"><rect x="4.5" y="1" width="3" height="10" fill="#9fb3bf" /></svg>
        Good site
      </li>
      <li>
        <svg width="12" height="12" aria-hidden="true"><rect x="4.5" y="1" width="3" height="10" fill="#2b313a" stroke="#5d6974" strokeWidth="0.5" /></svg>
        Dead site
      </li>
      <li>
        <svg width="12" height="12" aria-hidden="true"><rect x="4.5" y="1" width="3" height="10" fill="#e0a526" /></svg>
        Noisy site
      </li>
    </ul>
  );
}
