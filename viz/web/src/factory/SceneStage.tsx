import { Canvas } from "@react-three/fiber";
import { useEffect, useState } from "react";
import { ErrorBoundary } from "./ErrorBoundary.tsx";
import { useController, useFactory } from "./hooks.ts";
import { Legend } from "./Legend.tsx";
import { SceneContents, MODEL_URL } from "./Scene.tsx";
import { ShankMap } from "./ShankMap.tsx";
import { Check, Segmented } from "./ui.tsx";
import { layerVisibility } from "./visibility.ts";
import type { CameraPreset } from "./viewer.ts";
import type { ViewMode } from "./types.ts";

export function detectWebGL(): boolean {
  try {
    const canvas = document.createElement("canvas");
    return Boolean(canvas.getContext("webgl2") ?? canvas.getContext("webgl"));
  } catch {
    return false;
  }
}

const PRESETS: { value: CameraPreset; label: string }[] = [
  { value: "whole", label: "Whole brain" },
  { value: "dorsal", label: "Dorsal" },
  { value: "lateral", label: "Lateral" },
  { value: "shank", label: "Shank view" },
];

const MODES: { value: ViewMode; label: string }[] = [
  { value: "truth", label: "Truth" },
  { value: "detector", label: "Detector sees" },
  { value: "compare", label: "Compare" },
];

export function SceneStage() {
  const controller = useController();
  const mode = useFactory((s) => s.viewMode);
  const manifest = useFactory((s) => s.manifest);
  const preset = useFactory((s) => s.cameraPreset);
  const exaggerate = useFactory((s) => s.exaggerate);
  const showOthers = useFactory((s) => s.showOtherRegions);
  const tint = useFactory((s) => s.tintByRate);
  const isolated = useFactory((s) => s.isolatedRegion);
  const colorBy = useFactory((s) => s.colorBy);
  const modelError = useFactory((s) => s.modelError);
  const [webgl, setWebgl] = useState<boolean | null>(null);
  const layers = layerVisibility(mode);

  useEffect(() => {
    const ok = detectWebGL();
    setWebgl(ok);
    controller.store.patch({ webglOk: ok }, true);
  }, [controller]);

  const fallbackMessage = "3D view unavailable on this device. Timelines and inspector still work.";

  return (
    <section className="fx-stage" aria-label="3D scene">
      <div className="fx-stage-toolbar">
        <Segmented label="Camera preset" options={PRESETS} value={preset} onChange={(v) => controller.setCameraPreset(v)} />
        <Segmented label="View mode" options={MODES} value={mode} onChange={(v) => controller.setViewMode(v)} />
        <Check id="fx-exaggerate" label="Lateral x20 (exaggerated)" checked={exaggerate} onChange={(v) => controller.store.patch({ exaggerate: v }, true)} />
        <Check id="fx-others" label="Other regions, faint" checked={showOthers} onChange={(v) => controller.store.patch({ showOtherRegions: v }, true)} />
        <Check id="fx-tint" label="Tint = population rate" checked={tint} onChange={(v) => controller.store.patch({ tintByRate: v }, true)} />
        <label className="fx-inline-select">
          Neurons
          <select value={colorBy} onChange={(event) => controller.store.patch({ colorBy: event.target.value as "region" | "class" }, true)}>
            <option value="region">by region</option>
            <option value="class">by cell class</option>
          </select>
        </label>
        {isolated ? (
          <button type="button" className="fx-chip" onClick={() => controller.setIsolatedRegion(null)} aria-label={`Clear isolation of ${isolated}`}>
            Isolated: {isolated} · clear
          </button>
        ) : null}
      </div>
      <div className="fx-canvas-wrap">
        <div className="fx-pane-main">
        {webgl === false ? (
          <div className="fx-fallback" role="status">{fallbackMessage}</div>
        ) : webgl === true ? (
          <ErrorBoundary
            fallback={(message) => <div className="fx-fallback" role="alert">{fallbackMessage} <span className="fx-muted">({message})</span></div>}
            onError={() => controller.store.patch({ webglOk: false }, true)}
          >
            <Canvas
              camera={{ position: [-12.5, 5.5, 12.5], fov: 35, near: 0.1, far: 400 }}
              dpr={[1, 2]}
              gl={{ antialias: true, powerPreference: "high-performance" }}
              aria-label="Brain and probe, three dimensional"
            >
              <SceneContents />
            </Canvas>
          </ErrorBoundary>
        ) : null}
        {!manifest ? <div className="fx-overlay-note">Generate a session to draw the probe, neurons and events.</div> : null}
        {modelError ? (
          <div className="fx-overlay-note is-warn" role="status">
            Anatomy model not found at {MODEL_URL}. Drawing the probe only.
          </div>
        ) : null}
        {exaggerate ? (
          <div className="fx-overlay-note is-exag" role="status">
            Lateral offsets exaggerated x20. Positions along the shank are not changed.
          </div>
        ) : null}
        {tint ? (
          <div className="fx-overlay-note is-tint">
            Tint = population rate, last {Math.round(controller.store.log.rateWindowS * 1000)} ms
          </div>
        ) : null}
        {layers.neurons === false ? (
          <div className="fx-overlay-note is-tint">Detector view: neurons and true spikes hidden</div>
        ) : null}
        <details className="fx-legend-box">
          <summary>Legend: shapes and colours</summary>
          <Legend compact />
          <div className="fx-muted">Marker sizes are not to scale.</div>
        </details>
        </div>
        <ShankMap />
      </div>
    </section>
  );
}
