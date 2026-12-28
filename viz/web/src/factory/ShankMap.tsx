import { useMemo, useRef, useState } from "react";
import { LiveCanvas } from "./CanvasBox.tsx";
import { drawBackground } from "./canvasDraw.ts";
import { useController, useElementSize, useFactory } from "./hooks.ts";
import { PALETTE } from "./palette.ts";
import {
  LATERAL_HALF_UM,
  MAP_WINDOW_S,
  NEAR_SPAN_UM,
  mapScale,
  mapView,
  pickTarget,
  recentEvents,
  recentlyFired,
  selectedPositions,
  type HitTarget,
} from "./shankMap.ts";
import type { Manifest } from "./types.ts";
import { layerVisibility } from "./visibility.ts";

const LEFT = 40;
const RIGHT = 14;
const TOP = 8;
const BOTTOM = 30;

function diamond(ctx: CanvasRenderingContext2D, x: number, y: number, r: number): void {
  ctx.beginPath();
  ctx.moveTo(x, y - r);
  ctx.lineTo(x + r, y);
  ctx.lineTo(x, y + r);
  ctx.lineTo(x - r, y);
  ctx.closePath();
}

function triangle(ctx: CanvasRenderingContext2D, x: number, y: number, r: number): void {
  ctx.beginPath();
  ctx.moveTo(x, y - r);
  ctx.lineTo(x + r, y + r * 0.8);
  ctx.lineTo(x - r, y + r * 0.8);
  ctx.closePath();
}

function disc(ctx: CanvasRenderingContext2D, x: number, y: number, r: number): void {
  ctx.beginPath();
  ctx.arc(x, y, r, 0, 2 * Math.PI);
}

function niceStep(span: number): number {
  for (const step of [20, 50, 100, 200, 500, 1000]) if (span / step <= 8) return step;
  return 2000;
}

/** Shank face in micrometres: lateral x against depth, separate scales. Depth into tissue (z) is not drawn. */
export function ShankMap() {
  const controller = useController();
  const manifest = useFactory((s) => s.manifest);
  const mode = useFactory((s) => s.viewMode);
  const isolated = useFactory((s) => s.isolatedRegion);
  const [near, setNear] = useState(false);
  const bodyRef = useRef<HTMLDivElement>(null);
  const size = useElementSize(bodyRef);
  const targets = useRef<HitTarget[]>([]);
  const colors = useMemo(() => new Map((manifest?.regions ?? []).map((r) => [r.name, r.color])), [manifest]);
  const long = useMemo(() => shankSpan(manifest) > NEAR_SPAN_UM, [manifest]);
  const height = Math.max(0, size.height);

  const paint = (ctx: CanvasRenderingContext2D, width: number): void => {
    drawBackground(ctx, width, height);
    targets.current = [];
    if (!manifest) return;
    const state = controller.store.getState();
    const layers = layerVisibility(state.viewMode);
    const playhead = controller.drawnPlayhead(performance.now());
    const selected = selectedPositions(state.eventDetail, layers);
    const selectedNeuron = layers.neurons && state.selection?.kind === "neuron" ? state.selection.id : -1;
    const rowOf = new Map(manifest.neurons.id.map((id, row) => [id, row]));
    const events = recentEvents(manifest, state.raster, playhead, layers);
    const centre =
      selected?.truth?.[1] ??
      (selected ? (manifest.probe.sites[selected.channel]?.xyz_um[1] ?? null) : null) ??
      manifest.neurons.xyz_um[rowOf.get(selectedNeuron) ?? -1]?.[1] ??
      events[events.length - 1]?.site?.[1] ??
      0;
    const view = mapView(manifest, near, centre);
    const box = { left: LEFT, top: TOP, width: width - LEFT - RIGHT, height: height - TOP - BOTTOM };
    const scale = mapScale(view, box);

    // Region bands and axes.
    ctx.font = "10px Inter, system-ui, sans-serif";
    ctx.textBaseline = "middle";
    for (const segment of manifest.probe.segments) {
      const top = scale.y(Math.min(segment.y_hi_um, view.yHi));
      const bottom = scale.y(Math.max(segment.y_lo_um, view.yLo));
      if (bottom <= top) continue;
      ctx.globalAlpha = 0.12;
      ctx.fillStyle = layers.neurons ? (colors.get(segment.region) ?? PALETTE.muted) : PALETTE.muted;
      ctx.fillRect(box.left, top, box.width, bottom - top);
      ctx.globalAlpha = 1;
      if (bottom - top > 14) {
        ctx.textAlign = "right";
        ctx.fillStyle = PALETTE.muted;
        ctx.fillText(segment.region, box.left + box.width - 4, top + 8);
      }
    }
    ctx.fillStyle = PALETTE.muted;
    ctx.strokeStyle = PALETTE.line;
    ctx.textAlign = "right";
    const step = niceStep(view.yHi - view.yLo);
    for (let y = Math.ceil(view.yLo / step) * step; y <= view.yHi; y += step) {
      const py = Math.round(scale.y(y)) + 0.5;
      ctx.beginPath();
      ctx.moveTo(box.left, py);
      ctx.lineTo(box.left + box.width, py);
      ctx.stroke();
      ctx.fillText(String(y), box.left - 5, py);
    }
    ctx.textAlign = "center";
    for (const x of [-50, 0, 50]) ctx.fillText(String(x), scale.x(x), box.top + box.height + 9);
    ctx.fillText("lateral µm (depth µm on the left)", box.left + box.width / 2, box.top + box.height + 22);

    ctx.save();
    ctx.beginPath();
    ctx.rect(box.left, box.top, box.width, box.height);
    ctx.clip();
    for (const site of manifest.probe.sites) {
      const x = scale.x(site.xyz_um[0]);
      const y = scale.y(site.xyz_um[1]);
      ctx.fillStyle = site.status === "noisy" ? PALETTE.siteNoisy : PALETTE.lineStrong;
      if (site.status === "dead") {
        ctx.strokeStyle = PALETTE.faint;
        ctx.strokeRect(x - 3, y - 1.5, 6, 3);
      } else ctx.fillRect(x - 3, y - 1.5, 6, 3);
    }

    const at = (row: number): [number, number] | null => {
      const p = manifest.neurons.xyz_um[row];
      return p ? [scale.x(p[0]), scale.y(p[1])] : null;
    };
    if (layers.neurons) {
      const fired = recentlyFired(state.raster, playhead);
      manifest.neurons.id.forEach((id, row) => {
        const region = manifest.neurons.region[row] ?? "";
        const p = at(row);
        if (!p || (isolated !== null && region !== isolated)) return;
        const lit = fired.has(id);
        disc(ctx, p[0], p[1], lit ? 4.5 : 3.2);
        ctx.fillStyle = lit ? PALETTE.truth : (colors.get(region) ?? PALETTE.muted);
        ctx.globalAlpha = lit ? 1 : 0.65;
        ctx.fill();
        ctx.globalAlpha = 1;
        targets.current.push({ x: p[0], y: p[1], kind: "neuron", id });
      });
    }
    for (const event of events) {
      const truth = at(rowOf.get(event.neuron) ?? -1);
      if (event.kind === "missed") {
        if (!truth) continue;
        disc(ctx, truth[0], truth[1], 6.5);
        ctx.strokeStyle = PALETTE.missed;
        ctx.lineWidth = 1.6;
        ctx.stroke();
        ctx.lineWidth = 1;
        targets.current.push({ x: truth[0] + 5, y: truth[1], kind: "missed", id: event.id });
        continue;
      }
      const estimate = event.estimate ? [scale.x(event.estimate[0]), scale.y(event.estimate[1])] : null;
      if (layers.errors && estimate && truth && event.kind === "tp") {
        ctx.beginPath();
        ctx.moveTo(truth[0], truth[1]);
        ctx.lineTo(estimate[0]!, estimate[1]!);
        ctx.strokeStyle = PALETTE.text;
        ctx.globalAlpha = 0.6;
        ctx.stroke();
        ctx.globalAlpha = 1;
      }
      if (event.site) {
        const x = scale.x(event.site[0]);
        const y = scale.y(event.site[1]);
        diamond(ctx, x, y, 4.5);
        ctx.fillStyle = layers.outcomes && event.kind === "fp" ? PALETTE.detectionFp : PALETTE.detectionTp;
        ctx.fill();
        targets.current.push({ x, y, kind: "detection", id: event.id });
      }
      if (estimate) {
        triangle(ctx, estimate[0]!, estimate[1]!, 4);
        ctx.fillStyle = PALETTE.estimate;
        ctx.fill();
        targets.current.push({ x: estimate[0]!, y: estimate[1]!, kind: "detection", id: event.id });
      }
    }

    const ring = (um: [number, number]): void => {
      disc(ctx, scale.x(um[0]), scale.y(um[1]), 9);
      ctx.strokeStyle = PALETTE.text;
      ctx.lineWidth = 1.5;
      ctx.setLineDash([3, 2]);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.lineWidth = 1;
    };
    if (selected) {
      const site = manifest.probe.sites[selected.channel];
      if (selected.truth) ring(selected.truth);
      if (selected.estimate) ring(selected.estimate);
      if (!selected.truth && !selected.estimate && site) ring([site.xyz_um[0], site.xyz_um[1]]);
    }
    const chosen = manifest.neurons.xyz_um[rowOf.get(selectedNeuron) ?? -1];
    if (chosen) ring([chosen[0], chosen[1]]);
    ctx.restore();
  };

  return (
    <div className="fx-pane-inset" aria-label="Shank map">
      <div className="fx-inset-head fx-row fx-space">
        <span>
          Shank map <span className="fx-muted">· last {MAP_WINDOW_S * 1000} ms · lateral ±{LATERAL_HALF_UM} µm, stretched</span>
        </span>
        {long ? (
          <button type="button" className="fx-chip" aria-pressed={near} onClick={() => setNear(!near)}>
            {near ? "Full shank" : "Zoom to events"}
          </button>
        ) : null}
      </div>
      <div ref={bodyRef} className="fx-shank-body">
        {height > 0 ? (
          <LiveCanvas
            height={height}
            label={`Shank map in micrometres, ${mode} mode`}
            keyOf={() => {
              const s = controller.store.getState();
              const selection = s.selection ? `${s.selection.kind}${s.selection.id}` : "";
              const loaded = `${s.eventDetail?.index ?? ""}${s.eventDetail?.cls ?? ""}`;
              const playhead = Math.round(controller.drawnPlayhead(performance.now()) * 100);
              return [playhead, rasterKey(s.raster), s.viewMode, s.isolatedRegion, selection, loaded, near, manifest?.session_id].join("|");
            }}
            paint={({ ctx, width }) => paint(ctx, width)}
            onPointerDown={(event) => {
              const rect = event.currentTarget.getBoundingClientRect();
              const hit = pickTarget(targets.current, event.clientX - rect.left, event.clientY - rect.top);
              if (hit?.kind === "neuron") controller.selectNeuron(hit.id);
              else if (hit?.kind === "detection") controller.selectDetection(hit.id);
              else if (hit?.kind === "missed") controller.selectMissed(hit.id);
            }}
          />
        ) : null}
      </div>
    </div>
  );
}

function shankSpan(manifest: Manifest | null): number {
  const y = (manifest?.probe.sites ?? []).map((site) => site.xyz_um[1]);
  return y.length ? Math.max(...y) - Math.min(...y) : 0;
}

const rasterIds = new WeakMap<object, number>();
let nextRasterId = 1;
function rasterKey(raster: object | null): number {
  if (!raster) return 0;
  const known = rasterIds.get(raster);
  if (known !== undefined) return known;
  rasterIds.set(raster, nextRasterId);
  nextRasterId += 1;
  return nextRasterId - 1;
}
