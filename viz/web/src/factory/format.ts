// Pure display helpers. They format values the backend sent; they never derive a metric.

export type PriorsKind = "placeholder" | "calibrated" | "other";

export function priorsStatusKind(status: string): PriorsKind {
  const lower = status.toLowerCase();
  if (lower.includes("placeholder")) return "placeholder";
  if (lower.includes("ibl") || lower.includes("calibrated")) return "calibrated";
  return "other";
}

export function priorsBadgeText(kind: PriorsKind): string {
  if (kind === "placeholder") return "Placeholder priors";
  if (kind === "calibrated") return "IBL-calibrated priors";
  return "Priors: unverified status";
}

/** Fixed decimals with a dash for missing values, so columns of numbers stay aligned. */
export function fmtNumber(value: number | null | undefined, digits = 2): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "\u2014";
  return value.toFixed(digits);
}

export function fmtPercent(value: number | null | undefined, digits = 1): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "\u2014";
  return `${(value * 100).toFixed(digits)}%`;
}

export function fmtMicrons(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "\u2014";
  return value.toFixed(1);
}

export function fmtCount(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "\u2014";
  return Math.round(value).toLocaleString("en-GB");
}

export function fmtSeconds(value: number): string {
  return `${value.toFixed(3)} s`;
}

export function fmtVec(v: readonly number[] | null | undefined, digits = 1): string {
  if (!v) return "\u2014";
  return `[${v.map((x) => x.toFixed(digits)).join(", ")}]`;
}

/** Vector length between two points in the same frame. */
export function distance(a: readonly number[], b: readonly number[]): number {
  let sum = 0;
  for (let i = 0; i < Math.min(a.length, b.length); i += 1) {
    const d = (a[i] ?? 0) - (b[i] ?? 0);
    sum += d * d;
  }
  return Math.sqrt(sum);
}

/** Counts evidence labels, e.g. "7 measured, 6 placeholder". Accepts the object form or a plain string. */
export function evidenceSummary(evidence: Record<string, string> | string | null | undefined): string {
  if (!evidence) return "";
  if (typeof evidence === "string") return evidence;
  const counts = new Map<string, number>();
  for (const label of Object.values(evidence)) counts.set(label, (counts.get(label) ?? 0) + 1);
  return [...counts.entries()].map(([label, count]) => `${count} ${label}`).join(", ");
}
