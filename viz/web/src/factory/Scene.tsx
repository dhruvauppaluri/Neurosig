// Contents of the 3D Canvas. Everything here draws data the backend sent, after the viewer transform.
import { Line, OrbitControls, useGLTF } from "@react-three/drei";
import { useFrame, useThree, type ThreeEvent } from "@react-three/fiber";
import { Suspense, useEffect, useMemo, useRef, type MutableRefObject } from "react";
import * as THREE from "three";
import { ErrorBoundary } from "./ErrorBoundary.tsx";
import { useController, useFactory } from "./hooks.ts";
import { PALETTE } from "./palette.ts";
import { isRecent } from "./lanes.ts";
import { ROOT_NAME, ROOT_OPACITY, layerVisibility, modelRegionStyle, resolveRegion } from "./visibility.ts";
import { probeAxis, toViewerPoint, cameraPreset, extendedShank, type CameraPreset, type ProbeAxis } from "./viewer.ts";
import type { FactoryController } from "./controller.ts";
import type { FactoryState } from "./store.ts";
import type { Manifest, Vec3, ViewMode } from "./types.ts";

export const MODEL_URL = "/models/mouse-ccf.glb";
export const FLASH_SECONDS = 0.06;
export const RECENT_SECONDS = 1.0;
const FLASH_CAPACITY = 600;
const MARKER_CAPACITY = 256;
const NEURON_RADIUS_MM = 0.022;
const SITE_SIZE_MM = 0.03;
const DETECTION_SIZE_MM = 0.06;
const ESTIMATE_SIZE_MM = 0.05;
const TRUTH_SIZE_MM = 0.035;
const MISSED_SIZE_MM = 0.06;
const SHANK_EXTRA_TOP_MM = 1.4;
const SHANK_EXTRA_BOTTOM_MM = 0.4;
const CLASS_COLORS: Record<string, string> = { exc: PALETTE.classExc, inh: PALETTE.classInh };

/** Viewer-space arrays derived from the manifest, with the lateral exaggeration already applied. */
export interface SceneData {
  axis: ProbeAxis;
  siteP: Vec3[];
  siteStatus: ("good" | "dead" | "noisy")[];
  neuronIds: number[];
  neuronP: Vec3[];
  neuronRegion: string[];
  neuronCls: string[];
  neuronRowById: Map<number, number>;
  regionColor: Map<string, string>;
  crossed: Set<string>;
  exaggerate: boolean;
}

export function buildSceneData(manifest: Manifest, exaggerate: boolean, regionMeta: FactoryState["regionMeta"]): SceneData {
  const axis = probeAxis(manifest.probe.tip_mm, manifest.probe.top_mm, manifest.probe.up_mm);
  const regionColor = new Map<string, string>();
  for (const region of manifest.regions) regionColor.set(region.name, region.color);
  for (const region of regionMeta?.regions ?? []) regionColor.set(region.acronym, region.color_hex);
  const neuronRowById = new Map<number, number>();
  manifest.neurons.id.forEach((id, row) => neuronRowById.set(id, row));
  return {
    axis,
    siteP: manifest.probe.sites.map((site) => toViewerPoint(site.pos_mm, axis, exaggerate)),
    siteStatus: manifest.probe.sites.map((site) => site.status),
    neuronIds: manifest.neurons.id,
    neuronP: manifest.neurons.pos_mm.map((p) => toViewerPoint(p, axis, exaggerate)),
    neuronRegion: manifest.neurons.region,
    neuronCls: manifest.neurons.cls,
    neuronRowById,
    regionColor,
    crossed: new Set(manifest.probe.segments.map((segment) => segment.region)),
    exaggerate,
  };
}

const tmpMatrix = new THREE.Matrix4();
const tmpPosition = new THREE.Vector3();
const tmpQuaternion = new THREE.Quaternion();
const tmpScale = new THREE.Vector3();
const tmpColor = new THREE.Color();
const HIDDEN_SCALE = 0;

/** Writes one instance. A zero scale hides it without changing the instance count. */
function writeInstance(mesh: THREE.InstancedMesh, index: number, p: Vec3, scale: number, color: string | null): void {
  tmpPosition.set(p[0], p[1], p[2]);
  tmpScale.setScalar(scale);
  tmpMatrix.compose(tmpPosition, tmpQuaternion, tmpScale);
  mesh.setMatrixAt(index, tmpMatrix);
  if (color !== null) mesh.setColorAt(index, tmpColor.set(color));
}

function hideInstance(mesh: THREE.InstancedMesh, index: number): void {
  tmpPosition.set(0, 0, 0);
  tmpScale.setScalar(HIDDEN_SCALE);
  tmpMatrix.compose(tmpPosition, tmpQuaternion, tmpScale);
  mesh.setMatrixAt(index, tmpMatrix);
}

function flushInstances(mesh: THREE.InstancedMesh): void {
  mesh.instanceMatrix.needsUpdate = true;
  if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
}

/** The close-up always draws lateral offsets at x20; the whole-brain view follows the toggle. */
function useSceneData(): MutableRefObject<SceneData | null> {
  const manifest = useFactory((s) => s.manifest);
  const exaggerate = useFactory((s) => s.exaggerate);
  const regionMeta = useFactory((s) => s.regionMeta);
  const data = useMemo(
    () => (manifest ? buildSceneData(manifest, exaggerate, regionMeta) : null),
    [manifest, exaggerate, regionMeta],
  );
  const ref = useRef<SceneData | null>(data);
  ref.current = data;
  return ref;
}

// ---- camera ---------------------------------------------------------------

interface OrbitLike {
  target: THREE.Vector3;
  object: THREE.Camera;
  update: () => void;
}

export function CameraController({ dataRef }: { dataRef: MutableRefObject<SceneData | null> }) {
  const controller = useController();
  const serial = useFactory((s) => s.cameraSerial);
  const controls = useThree((s) => s.controls) as unknown as OrbitLike | null;
  useEffect(() => {
    const data = dataRef.current;
    const preset: CameraPreset = controller.store.getState().cameraPreset;
    if (!controls || serial === 0) return;
    const axis = data?.axis ?? probeAxis([0, 0, 0], [0, 1, 0], [0, 1, 0]);
    const view = cameraPreset(preset, axis);
    controls.object.position.set(view.position[0], view.position[1], view.position[2]);
    controls.target.set(view.target[0], view.target[1], view.target[2]);
    controls.update();
    // Preset changes arrive through cameraSerial; the data ref is read fresh.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [serial, controls]);
  return null;
}

// ---- anatomy --------------------------------------------------------------

interface ModelEntry {
  mesh: THREE.Mesh;
  region: string | null;
  isRoot: boolean;
  material: THREE.MeshStandardMaterial;
  coloured: string | null;
}

export function BrainModel({ dataRef }: { dataRef: MutableRefObject<SceneData | null> }) {
  const controller = useController();
  const gltf = useGLTF(MODEL_URL, false) as unknown as { scene: THREE.Object3D };
  const scene = useMemo(() => gltf.scene.clone(true), [gltf]);
  const entries = useRef<ModelEntry[]>([]);
  const regionMeta = useFactory((s) => s.regionMeta);
  const knownRef = useRef<Set<string>>(new Set());
  knownRef.current = new Set([
    ...(regionMeta?.regions.map((r) => r.acronym) ?? []),
    ...(dataRef.current ? [...dataRef.current.regionColor.keys()] : []),
  ]);

  useEffect(() => {
    const list: ModelEntry[] = [];
    scene.traverse((object) => {
      if (!(object instanceof THREE.Mesh)) return;
      const names: string[] = [];
      let cursor: THREE.Object3D | null = object;
      while (cursor) {
        names.push(cursor.name);
        cursor = cursor.parent;
      }
      const isRoot = object.name === ROOT_NAME || names.includes(ROOT_NAME);
      const region = resolveRegion(names, knownRef.current);
      const material = new THREE.MeshStandardMaterial({
        color: "#dfe8ee",
        roughness: 0.9,
        transparent: true,
        opacity: 0,
        depthWrite: false,
        side: THREE.DoubleSide,
      });
      object.material = material;
      list.push({ mesh: object, region, isRoot, material, coloured: null });
    });
    entries.current = list;
    return () => {
      for (const entry of list) entry.material.dispose();
    };
    // Built once per loaded model; styling happens per frame below.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [scene]);

  useFrame(() => {
    const state = controller.store.getState();
    const data = dataRef.current;
    const rates = controller.store.log.regionRates;
    let maxRate = 0;
    for (const value of Object.values(rates)) maxRate = Math.max(maxRate, value);
    for (const entry of entries.current) {
      if (entry.isRoot) {
        entry.mesh.visible = true;
        entry.material.opacity = ROOT_OPACITY;
        continue;
      }
      const hex = entry.region !== null ? (data?.regionColor.get(entry.region) ?? null) : null;
      if (hex !== null && hex !== entry.coloured) {
        entry.material.color.set(hex);
        entry.coloured = hex;
      }
      const region = entry.region;
      const crossed = region !== null && (data?.crossed.has(region) ?? false);
      const style = modelRegionStyle({
        region: region ?? "",
        crossed,
        isolated: state.isolatedRegion,
        showOthers: state.showOtherRegions,
        tintByRate: state.tintByRate,
        rateHz: region !== null ? (rates[region] ?? null) : null,
        maxRateHz: maxRate,
      });
      entry.mesh.visible = style.visible && region !== null;
      entry.material.opacity = style.opacity;
    }
  });

  return (
    <primitive
      object={scene}
      onClick={(event: ThreeEvent<MouseEvent>) => {
        event.stopPropagation();
        const names: string[] = [];
        let cursor: THREE.Object3D | null = event.object;
        while (cursor) {
          names.push(cursor.name);
          cursor = cursor.parent;
        }
        const region = resolveRegion(names, knownRef.current);
        if (region === null) return;
        const current = controller.store.getState().isolatedRegion;
        controller.setIsolatedRegion(current === region ? null : region);
      }}
    />
  );
}

// ---- probe ----------------------------------------------------------------

export function Probe({ dataRef }: { dataRef: MutableRefObject<SceneData | null> }) {
  const manifest = useFactory((s) => s.manifest);
  const data = dataRef.current;
  const siteRef = useRef<THREE.InstancedMesh>(null);
  const siteCount = manifest?.probe.sites.length ?? 0;
  // Display only: the recorded shank is extended past both ends so it reads as leaving the brain.
  const shank = useMemo<Vec3[] | null>(() => {
    if (!manifest) return null;
    const axis = probeAxis(manifest.probe.tip_mm, manifest.probe.top_mm, manifest.probe.up_mm);
    const { from, to } = extendedShank(axis, SHANK_EXTRA_TOP_MM, SHANK_EXTRA_BOTTOM_MM);
    return [from, to];
  }, [manifest]);

  useEffect(() => {
    const mesh = siteRef.current;
    const current = dataRef.current;
    if (!mesh || !current) return;
    current.siteP.forEach((p, i) => {
      const status = current.siteStatus[i] ?? "good";
      const color = status === "dead" ? PALETTE.siteDead : status === "noisy" ? PALETTE.siteNoisy : PALETTE.siteGood;
      writeInstance(mesh, i, p, SITE_SIZE_MM, color);
    });
    flushInstances(mesh);
  }, [manifest, dataRef, data?.exaggerate]);

  return (
    <group>
      {shank ? <Line points={shank} color={PALETTE.text} lineWidth={2.2} /> : null}
      {siteCount > 0 ? (
        <instancedMesh key={`sites-${siteCount}-${manifest?.session_id}`} ref={siteRef} args={[undefined, undefined, siteCount]} frustumCulled={false}>
          <boxGeometry args={[1, 1, 1]} />
          <meshBasicMaterial />
        </instancedMesh>
      ) : null}
    </group>
  );
}

// ---- neurons --------------------------------------------------------------

export function NeuronCloud({ dataRef }: { dataRef: MutableRefObject<SceneData | null> }) {
  const manifest = useFactory((s) => s.manifest);
  const mode = useFactory((s) => s.viewMode);
  const isolated = useFactory((s) => s.isolatedRegion);
  const colorBy = useFactory((s) => s.colorBy);
  const exaggerate = useFactory((s) => s.exaggerate);
  const meshRef = useRef<THREE.InstancedMesh>(null);
  const count = manifest?.neurons.id.length ?? 0;

  useEffect(() => {
    const mesh = meshRef.current;
    const data = dataRef.current;
    if (!mesh || !data) return;
    const layers = layerVisibility(mode as ViewMode);
    data.neuronP.forEach((p, i) => {
      const region = data.neuronRegion[i] ?? "";
      const visible = layers.neurons && (isolated === null || region === isolated);
      if (!visible) {
        hideInstance(mesh, i);
        return;
      }
      const color = colorBy === "region" ? (data.regionColor.get(region) ?? "#8a9aa6") : (CLASS_COLORS[data.neuronCls[i] ?? ""] ?? PALETTE.classInh);
      writeInstance(mesh, i, p, NEURON_RADIUS_MM, color);
    });
    flushInstances(mesh);
  }, [manifest, mode, isolated, colorBy, exaggerate, dataRef]);

  if (count === 0) return null;
  return (
    <instancedMesh key={`neurons-${count}-${manifest?.session_id}`} ref={meshRef} args={[undefined, undefined, count]} frustumCulled={false}>
      <sphereGeometry args={[1, 6, 5]} />
      <meshBasicMaterial />
    </instancedMesh>
  );
}

// ---- spike flashes and recent markers ---------------------------------------

export function Flashes({ dataRef }: { dataRef: MutableRefObject<SceneData | null> }) {
  const controller = useController();
  const ref = useRef<THREE.InstancedMesh>(null);
  useEffect(() => {
    const mesh = ref.current;
    if (mesh) {
      for (let i = 0; i < FLASH_CAPACITY; i += 1) hideInstance(mesh, i);
      flushInstances(mesh);
    }
  }, []);
  useFrame(() => {
    const mesh = ref.current;
    const data = dataRef.current;
    if (!mesh || !data) return;
    const state = controller.store.getState();
    const show = layerVisibility(state.viewMode).truthSpikes;
    const playhead = controller.drawnPlayhead(performance.now());
    const spikes = controller.store.log.spikes;
    let slot = 0;
    spikes.forEach((spike) => {
      if (slot >= FLASH_CAPACITY) return;
      const row = data.neuronRowById.get(spike.n);
      const age = playhead - spike.t;
      const active = show && row !== undefined && age >= 0 && age < FLASH_SECONDS;
      if (active && row !== undefined) {
        const scale = NEURON_RADIUS_MM * (1.6 + 2.2 * (1 - age / FLASH_SECONDS));
        writeInstance(mesh, slot, data.neuronP[row] ?? [0, 0, 0], scale, PALETTE.truth);
      } else {
        hideInstance(mesh, slot);
      }
      slot += 1;
    });
    for (let i = slot; i < FLASH_CAPACITY; i += 1) hideInstance(mesh, i);
    flushInstances(mesh);
  });
  return (
    <instancedMesh ref={ref} args={[undefined, undefined, FLASH_CAPACITY]} frustumCulled={false}>
      <sphereGeometry args={[1, 6, 5]} />
      <meshBasicMaterial />
    </instancedMesh>
  );
}

export function RecentMarkers({ dataRef }: { dataRef: MutableRefObject<SceneData | null> }) {
  const controller = useController();
  const detRef = useRef<THREE.InstancedMesh>(null);
  const estRef = useRef<THREE.InstancedMesh>(null);
  const truthRef = useRef<THREE.InstancedMesh>(null);
  const missRef = useRef<THREE.InstancedMesh>(null);
  const errRef = useRef<THREE.LineSegments>(null);
  const errPositions = useMemo(() => new Float32Array(MARKER_CAPACITY * 2 * 3), []);
  const errGeometry = useMemo(() => {
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(errPositions, 3));
    return geometry;
  }, [errPositions]);
  const missGeometry = useMemo(() => {
    const geometry = new THREE.TorusGeometry(1, 0.22, 6, 14);
    geometry.rotateX(Math.PI / 2);
    return geometry;
  }, []);

  useEffect(() => () => {
    errGeometry.dispose();
    missGeometry.dispose();
  }, [errGeometry, missGeometry]);

  useFrame(() => {
    const data = dataRef.current;
    const det = detRef.current;
    const est = estRef.current;
    const truth = truthRef.current;
    const miss = missRef.current;
    const err = errRef.current;
    if (!data || !det || !est || !truth || !miss || !err) return;
    const state = controller.store.getState();
    const layers = layerVisibility(state.viewMode);
    const playhead = controller.drawnPlayhead(performance.now());
    const log = controller.store.log;

    let d = 0;
    let e = 0;
    let tr = 0;
    let m = 0;
    let s = 0;
    const neuronP = (id: number): Vec3 | null => {
      const row = data.neuronRowById.get(id);
      return row === undefined ? null : (data.neuronP[row] ?? null);
    };

    log.detections.forEach((detection) => {
      if (!isRecent(detection.t, playhead, RECENT_SECONDS)) return;
      if (layers.detections && d < MARKER_CAPACITY && detection.ch >= 0) {
        const site = data.siteP[detection.ch];
        if (site) {
          writeInstance(det, d, site, DETECTION_SIZE_MM, layers.outcomes && detection.cls === "fp" ? PALETTE.detectionFp : PALETTE.detectionTp);
          d += 1;
        }
      }
      if (layers.estimates && detection.est !== null && e < MARKER_CAPACITY) {
        const p = toViewerPoint(detection.est, data.axis, data.exaggerate);
        writeInstance(est, e, p, ESTIMATE_SIZE_MM, PALETTE.estimate);
        e += 1;
      }
      if (layers.truthMarkers && detection.cls === "tp" && detection.n >= 0 && tr < MARKER_CAPACITY) {
        const truthP = neuronP(detection.n);
        if (truthP) {
          writeInstance(truth, tr, truthP, TRUTH_SIZE_MM, PALETTE.truth);
          tr += 1;
        }
      }
      if (layers.errors && detection.cls === "tp" && detection.n >= 0 && detection.est !== null && s < MARKER_CAPACITY) {
        const truthP = neuronP(detection.n);
        if (truthP) {
          const p = toViewerPoint(detection.est, data.axis, data.exaggerate);
          const base = s * 6;
          errPositions[base] = truthP[0];
          errPositions[base + 1] = truthP[1];
          errPositions[base + 2] = truthP[2];
          errPositions[base + 3] = p[0];
          errPositions[base + 4] = p[1];
          errPositions[base + 5] = p[2];
          s += 1;
        }
      }
    });

    log.missed.forEach((missed) => {
      if (!isRecent(missed.t, playhead, RECENT_SECONDS)) return;
      if (!layers.missedSpikes || m >= MARKER_CAPACITY) return;
      const p = neuronP(missed.n);
      if (p) {
        writeInstance(miss, m, p, MISSED_SIZE_MM, PALETTE.missed);
        m += 1;
      }
    });

    for (let i = d; i < MARKER_CAPACITY; i += 1) hideInstance(det, i);
    for (let i = e; i < MARKER_CAPACITY; i += 1) hideInstance(est, i);
    for (let i = tr; i < MARKER_CAPACITY; i += 1) hideInstance(truth, i);
    for (let i = m; i < MARKER_CAPACITY; i += 1) hideInstance(miss, i);
    flushInstances(det);
    flushInstances(est);
    flushInstances(truth);
    flushInstances(miss);
    const attribute = errGeometry.getAttribute("position") as THREE.BufferAttribute;
    attribute.needsUpdate = true;
    errGeometry.setDrawRange(0, s * 2);
  });

  const octa = useMemo(() => new THREE.OctahedronGeometry(1), []);
  const tetra = useMemo(() => new THREE.TetrahedronGeometry(1), []);
  const sphere = useMemo(() => new THREE.SphereGeometry(1, 8, 6), []);

  return (
    <group>
      <instancedMesh ref={detRef} args={[octa, undefined, MARKER_CAPACITY]} frustumCulled={false}>
        <meshBasicMaterial />
      </instancedMesh>
      <instancedMesh ref={estRef} args={[tetra, undefined, MARKER_CAPACITY]} frustumCulled={false}>
        <meshBasicMaterial />
      </instancedMesh>
      <instancedMesh ref={truthRef} args={[sphere, undefined, MARKER_CAPACITY]} frustumCulled={false}>
        <meshBasicMaterial />
      </instancedMesh>
      <instancedMesh ref={missRef} args={[missGeometry, undefined, MARKER_CAPACITY]} frustumCulled={false}>
        <meshBasicMaterial />
      </instancedMesh>
      <lineSegments ref={errRef} geometry={errGeometry} frustumCulled={false}>
        <lineBasicMaterial color={PALETTE.text} transparent opacity={0.75} depthWrite={false} />
      </lineSegments>
    </group>
  );
}

/** Anatomy, probe, neurons, flashes and recent markers. The shank face in micrometres is ShankMap. */
export function SceneContents() {
  const dataRef = useSceneData();
  const controller = useController();
  const modelAvailable = useFactory((s) => s.modelAvailable);
  return (
    <>
      <color attach="background" args={[PALETTE.bg]} />
      <ambientLight intensity={1.0} />
      <directionalLight position={[10, 15, 10]} intensity={0.5} />
      <OrbitControls makeDefault enableDamping={false} minDistance={0.8} maxDistance={120} />
      <CameraController dataRef={dataRef} />
      {modelAvailable ? (
        <ErrorBoundary
          fallback={() => null}
          onError={(message) => controller.store.patch({ modelError: message }, true)}
        >
          <Suspense fallback={null}>
            <BrainModel dataRef={dataRef} />
          </Suspense>
        </ErrorBoundary>
      ) : null}
      <Probe dataRef={dataRef} />
      <NeuronCloud dataRef={dataRef} />
      <Flashes dataRef={dataRef} />
      <RecentMarkers dataRef={dataRef} />
    </>
  );
}
