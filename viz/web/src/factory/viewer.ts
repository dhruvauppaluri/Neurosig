// Display transform for the 3D view. Errors are never computed here; this only changes where things are drawn.
import type { Vec3 } from "./types.ts";

export const LATERAL_EXAGGERATION = 20;
export type CameraPreset = "whole" | "dorsal" | "lateral" | "shank";

/** The probe axis in viewer millimetres: a point on the shank and the unit vector of probe +y. */
export interface ProbeAxis {
  origin: Vec3;
  up: Vec3;
  lengthMm: number;
}

export function normalize(v: Vec3): Vec3 {
  const length = Math.hypot(v[0], v[1], v[2]);
  if (length === 0) return [0, 1, 0];
  return [v[0] / length, v[1] / length, v[2] / length];
}

export function cross(a: Vec3, b: Vec3): Vec3 {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}

export function dot(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

export function probeAxis(tip: Vec3, top: Vec3, upMm: Vec3): ProbeAxis {
  const up = normalize(upMm);
  const lengthMm = Math.hypot(top[0] - tip[0], top[1] - tip[1], top[2] - tip[2]);
  return { origin: tip, up, lengthMm };
}

/** Splits a viewer point into its distance along the shank and its perpendicular offset. */
export function decomposeAlongShank(point: Vec3, axis: ProbeAxis): { axialMm: number; lateral: Vec3 } {
  const rel: Vec3 = [point[0] - axis.origin[0], point[1] - axis.origin[1], point[2] - axis.origin[2]];
  const axialMm = dot(rel, axis.up);
  const lateral: Vec3 = [
    rel[0] - axialMm * axis.up[0],
    rel[1] - axialMm * axis.up[1],
    rel[2] - axialMm * axis.up[2],
  ];
  return { axialMm, lateral };
}

/**
 * Display position. With exaggeration on, the offset from the shank line is multiplied by `factor`; the
 * position along the shank is unchanged.
 */
export function toViewerPoint(point: Vec3, axis: ProbeAxis, exaggerate: boolean, factor = LATERAL_EXAGGERATION): Vec3 {
  if (!exaggerate) return point;
  const { axialMm, lateral } = decomposeAlongShank(point, axis);
  return [
    axis.origin[0] + axialMm * axis.up[0] + factor * lateral[0],
    axis.origin[1] + axialMm * axis.up[1] + factor * lateral[1],
    axis.origin[2] + axialMm * axis.up[2] + factor * lateral[2],
  ];
}

/** Camera position and orbit target for a preset. Distances are in viewer millimetres. */
export function cameraPreset(name: CameraPreset, axis: ProbeAxis): { position: Vec3; target: Vec3 } {
  const origin: Vec3 = [0, 0, 0];
  if (name === "whole") return { position: [-12.5, 5.5, 12.5], target: origin };
  if (name === "dorsal") return { position: [0, 30, 0.01], target: origin };
  if (name === "lateral") return { position: [30, 0, 0.01], target: origin };
  const target: Vec3 = [
    axis.origin[0] + 0.5 * axis.lengthMm * axis.up[0],
    axis.origin[1] + 0.5 * axis.lengthMm * axis.up[1],
    axis.origin[2] + 0.5 * axis.lengthMm * axis.up[2],
  ];
  // Perpendicular to the shank, so the lateral offsets are visible from the side.
  const reference: Vec3 = Math.abs(axis.up[2]) < 0.9 ? [0, 0, 1] : [1, 0, 0];
  const side = normalize(cross(axis.up, reference));
  const distanceMm = Math.max(2.5, 0.9 * axis.lengthMm);
  return {
    position: [target[0] + distanceMm * side[0], target[1] + distanceMm * side[1], target[2] + distanceMm * side[2]],
    target,
  };
}

/**
 * Display-only extension of the shank line beyond its recorded ends, so it reads as coming out of the brain.
 * Positions of sites, neurons and events are not changed.
 */
export function extendedShank(axis: ProbeAxis, extraTopMm: number, extraBottomMm: number): { from: Vec3; to: Vec3 } {
  const top = axis.origin.map((v, i) => v + axis.up[i]! * (axis.lengthMm + extraTopMm)) as Vec3;
  const bottom = axis.origin.map((v, i) => v - axis.up[i]! * extraBottomMm) as Vec3;
  return { from: bottom, to: top };
}
