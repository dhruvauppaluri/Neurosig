/** Display helpers for the Brain Factory dashboard.

Factory coordinates stay in probe micrometers. The stylized human millimetre
transform is not applied, and these volumes are not Allen CCF registration.
*/

export const FACTORY_FRAME = "probe_um";
export const FACTORY_UNITS = "micrometer";

export const REGION_COLORS: Record<string, string> = {
  VISp: "#4cc9f0",
  CA1: "#f72585",
  MOs: "#ffd166",
  TH: "#80ffdb",
};

export function factoryPointToDisplay(xyzUm: [number, number, number]): [number, number, number] {
  // Uniform display scale only. This is not the viewer millimetre probe map
  // and not an atlas registration.
  return [xyzUm[0] * 0.01, xyzUm[1] * 0.01, xyzUm[2] * 0.01];
}

export function anatomyHonesty(): string {
  return (
    "Simplified mouse-brain surface and region volumes. Not Allen CCF registered meshes. " +
    "The existing brain.glb is a stylized human-looking mesh and is not a mouse brain."
  );
}

export function flashHonesty(): string {
  return "Spike flashes use visualization decay, not axonal propagation.";
}
