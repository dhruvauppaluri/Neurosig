// One accent (teal) plus the fixed semantic colours. Every colour here is also paired with a shape in the legend.
export const PALETTE = {
  bg: "#0c0f12",
  panel: "#11161b",
  panelRaised: "#161c22",
  line: "#242c35",
  lineStrong: "#34404b",
  text: "#d5dde3",
  muted: "#8b98a3",
  faint: "#5d6974",
  accent: "#3fc1b0",
  warn: "#e0a526",
  truth: "#f5f7f8",
  detectionTp: "#3fc1b0",
  detectionFp: "#f0823a",
  missed: "#d64fb4",
  estimate: "#f2d54e",
  siteGood: "#9fb3bf",
  siteDead: "#2b313a",
  siteNoisy: "#e0a526",
  classExc: "#c7d3dd",
  classInh: "#7aa6c2",
} as const;

export function mixHex(a: string, b: string, t: number): string {
  const pa = parseHex(a);
  const pb = parseHex(b);
  const k = Math.min(1, Math.max(0, t));
  const channel = (i: number): number => Math.round((pa[i] ?? 0) + ((pb[i] ?? 0) - (pa[i] ?? 0)) * k);
  return `rgb(${channel(0)}, ${channel(1)}, ${channel(2)})`;
}

export function parseHex(hex: string): [number, number, number] {
  const clean = hex.replace("#", "");
  const full = clean.length === 3 ? clean.split("").map((c) => c + c).join("") : clean.padEnd(6, "0");
  const value = Number.parseInt(full.slice(0, 6), 16);
  if (Number.isNaN(value)) return [128, 128, 128];
  return [(value >> 16) & 255, (value >> 8) & 255, value & 255];
}
