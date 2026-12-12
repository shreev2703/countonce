"use client";

import { Line, OrbitControls, Text } from "@react-three/drei";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { useEffect, useMemo, useRef } from "react";
import * as THREE from "three";
import type { OrbitControls as OrbitControlsImpl } from "three-stdlib";

import {
  cameraFovDeg,
  frustumCorners,
  lodStride,
  markerStatusColor,
  pickLabels,
  type LabelRect,
  objectLabel,
  sceneBounds,
  sceneFrame,
  type CameraPose,
  type Detection,
  type Vec3,
} from "@/lib/result-view/model";
import { sightingPlan, type MergeProgress } from "@/lib/result-view/merge";
import type { MarkersDoc } from "@/lib/schemas/result";

export type ViewCommand = { kind: "reset" | "top" | "camera" | "object"; id?: number; n: number };

export interface ViewerProps {
  xyz: Float32Array;
  rgb: Uint8Array;
  maxPoints: number;
  markers: MarkersDoc["markers"];
  cameras: CameraPose[];
  rejected: Detection[];
  showRejected: boolean;
  /** Draw every camera frustum; the selected camera is always drawn. */
  showCameras: boolean;
  /** Every kept sighting, animated into its merged object as `merge.value` goes 0 to 1. */
  sightings: Detection[];
  merge: MergeProgress;
  /** Marker ids whose 3D position is far from every scene point (drawn in a warning colour). */
  outliers: Set<number>;
  selectedObject: number | null;
  hoverObject: number | null;
  highlightObject: number | null;
  selectedCamera: number | null;
  command: ViewCommand;
  reducedMotion: boolean;
  onSelectObject: (id: number | null) => void;
  onHoverObject: (id: number | null) => void;
  onSelectCamera: (view: number) => void;
  onReady: (gl: THREE.WebGLRenderer) => void;
}

/** Default viewpoint offset (in scene radii) in the scene's own upright frame. */
function viewOffset(frame: ReturnType<typeof sceneFrame>, a: number, b: number, c: number): THREE.Vector3 {
  const { up, side, back } = frame;
  return new THREE.Vector3(...side).multiplyScalar(a).add(new THREE.Vector3(...back).multiplyScalar(b)).add(new THREE.Vector3(...up).multiplyScalar(c));
}
/** Bundled so labels never wait on a font CDN (troika fetches one when no font is given). */
const LABEL_FONT = "/fonts/geist-semibold.ttf";

/** Round, soft-edged sprite so points read as dots instead of squares. */
function useSoftDot(): THREE.Texture {
  const tex = useMemo(() => {
    const c = document.createElement("canvas");
    c.width = c.height = 64;
    const g = c.getContext("2d")!;
    const grad = g.createRadialGradient(32, 32, 0, 32, 32, 32);
    grad.addColorStop(0, "rgba(255,255,255,1)");
    grad.addColorStop(0.55, "rgba(255,255,255,0.9)");
    grad.addColorStop(1, "rgba(255,255,255,0)");
    g.fillStyle = grad;
    g.fillRect(0, 0, 64, 64);
    return new THREE.CanvasTexture(c);
  }, []);
  useEffect(() => () => tex.dispose(), [tex]);
  return tex;
}

function PointCloud({ xyz, rgb, maxPoints }: Pick<ViewerProps, "xyz" | "rgb" | "maxPoints">) {
  const geometry = useMemo(() => {
    const n = xyz.length / 3;
    const stride = lodStride(n, maxPoints);
    const m = Math.ceil(n / stride);
    const pos = new Float32Array(m * 3);
    const col = new Float32Array(m * 3);
    for (let i = 0, j = 0; i < n; i += stride, j++) {
      for (let k = 0; k < 3; k++) {
        pos[j * 3 + k] = xyz[i * 3 + k] ?? 0;
        col[j * 3 + k] = (rgb[i * 3 + k] ?? 0) / 255;
      }
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    g.setAttribute("color", new THREE.BufferAttribute(col, 3));
    return g;
  }, [xyz, rgb, maxPoints]);
  useEffect(() => () => geometry.dispose(), [geometry]);
  const dot = useSoftDot();
  return (
    <points geometry={geometry}>
      <pointsMaterial size={0.022} sizeAttenuation vertexColors map={dot} alphaTest={0.25} transparent depthWrite={false} />
    </points>
  );
}

/** One dot per kept sighting; positions lerp from the photo-level 3D point to the merged object. */
function Sightings({ detections, markers, merge }: { detections: Detection[]; markers: MarkersDoc["markers"]; merge: MergeProgress }) {
  const plan = useMemo(() => sightingPlan(markers, detections), [markers, detections]);
  const dot = useSoftDot();
  const geo = useMemo(() => {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(plan.from), 3));
    return g;
  }, [plan]);
  useEffect(() => () => geo.dispose(), [geo]);
  const ref = useRef<THREE.Points>(null);
  const mat = useRef<THREE.PointsMaterial>(null);
  const shown = useRef(-1);
  useFrame(() => {
    const p = merge.value;
    if (p === shown.current) return;
    shown.current = p;
    const attr = geo.getAttribute("position") as THREE.BufferAttribute;
    const arr = attr.array as Float32Array;
    for (let i = 0; i < arr.length; i++) arr[i] = plan.from[i]! + (plan.to[i]! - plan.from[i]!) * p;
    attr.needsUpdate = true;
    // Once merged the object spheres carry the picture, so the dots dissolve into them.
    if (mat.current) mat.current.opacity = 1 - Math.max(0, (p - 0.85) / 0.15);
    if (ref.current) ref.current.visible = p < 0.999;
  });
  return (
    <points ref={ref} geometry={geo} renderOrder={5} frustumCulled={false}>
      <pointsMaterial ref={mat} size={0.05} sizeAttenuation color="#fbbf24" map={dot} alphaTest={0.2} transparent depthWrite={false} />
    </points>
  );
}

function Marker({
  m,
  active,
  selected,
  dimmed,
  reducedMotion,
  merge,
  outlier,
  onSelect,
  onHover,
}: {
  outlier: boolean;
  merge: MergeProgress;
  m: MarkersDoc["markers"][number];
  active: boolean;
  selected: boolean;
  dimmed: boolean;
  reducedMotion: boolean;
  onSelect: () => void;
  onHover: (on: boolean) => void;
}) {
  const ref = useRef<THREE.Mesh>(null);
  const mat = useRef<THREE.MeshStandardMaterial>(null);
  const base = dimmed ? 0.12 : active || selected ? 0.5 : 0.28;
  useFrame(({ clock }) => {
    if (!ref.current) return;
    const p = merge.value;
    // Objects fade in over the second half of the merge; hidden objects cannot be picked.
    const fade = Math.min(1, Math.max(0, (p - 0.4) / 0.6));
    ref.current.visible = fade > 0.02;
    if (mat.current) mat.current.opacity = base * fade;
    const s = active && !reducedMotion ? 1 + 0.15 * Math.sin(clock.elapsedTime * 6) : 1;
    ref.current.scale.setScalar(s);
  });
  const color = selected ? "#f59e0b" : active ? "#fbbf24" : baseColor(m, outlier);
  return (
    <group position={m.xyz}>
      <mesh
        ref={ref}
        onClick={(e) => {
          e.stopPropagation();
          onSelect();
        }}
        onPointerOver={(e) => {
          e.stopPropagation();
          onHover(true);
        }}
        onPointerOut={() => onHover(false)}
      >
        <sphereGeometry args={[Math.max(m.size / 2, 0.05), 24, 16]} />
        <meshStandardMaterial ref={mat} color={color} emissive={color} emissiveIntensity={0.25} transparent depthWrite={false} opacity={base} />
      </mesh>
    </group>
  );
}

/** Objects that landed far from any scene point (depth error). */
const OUTLIER_COLOR = "#d946ef";
const SEEN_ONCE_COLOR = "#64748b";
const CONFIDENT_BLUE = "#2546f0";

/** Resting colour of an object: wrong place > status colour; a confident object seen in one photo is slate. */
function baseColor(m: MarkersDoc["markers"][number], outlier: boolean): string {
  if (outlier) return OUTLIER_COLOR;
  const c = markerStatusColor(m);
  return c === CONFIDENT_BLUE && m.members.length === 1 ? SEEN_ONCE_COLOR : c;
}

/** Label chip metrics in screen pixels (constant at any zoom). */
const LABEL_H_PX = 14;
const LABEL_FONT_PX = 9;
const labelWidthPx = (text: string) => Math.round(6 + 5.4 * text.length);
const DOT_PX = 3.5;
const NEAR_LABELS = 15;
const STAMP_MS = 200;

/**
 * Level of detail for object numbers. Candidates are ordered selected, hovered, then nearest to the
 * camera; each is projected to a screen rect and kept only if it overlaps no rect already kept (greedy),
 * up to NEAR_LABELS + the focus ones. Every other object is a small status-coloured dot. Chips and
 * dots are scaled by camera distance each frame so they stay the same pixel size at any zoom. The
 * result is mirrored (throttled) onto the viewer container as data-visible-labels, data-max-label-px
 * and data-label-rects (JSON, canvas pixels) so tests can check for overlaps.
 */
function MarkerLabels({
  markers,
  selectedId,
  hoverId,
  outliers,
  merge,
}: {
  markers: MarkersDoc["markers"];
  selectedId: number | null;
  hoverId: number | null;
  outliers: Set<number>;
  merge: MergeProgress;
}) {
  const groups = useRef<(THREE.Group | null)[]>([]);
  const chips = useRef<(THREE.Group | null)[]>([]);
  const dots = useRef<(THREE.Mesh | null)[]>([]);
  const last = useRef(0);
  const focus = useRef({ selectedId, hoverId });
  useEffect(() => {
    focus.current = { selectedId, hoverId };
  }, [selectedId, hoverId]);
  const positions = useMemo(() => markers.map((m) => new THREE.Vector3(...m.xyz)), [markers]);
  const texts = useMemo(() => markers.map((m) => objectLabel(m.id)), [markers]);
  const ndc = useMemo(() => new THREE.Vector3(), []);

  useFrame(({ camera, gl, size }) => {
    const cam = camera as THREE.PerspectiveCamera;
    const dists = positions.map((p) => p.distanceTo(cam.position));
    const idxOf = (id: number | null) => (id === null ? -1 : markers.findIndex((m) => m.id === id));
    const order: number[] = [];
    for (const i of [idxOf(focus.current.selectedId), idxOf(focus.current.hoverId)]) if (i >= 0 && !order.includes(i)) order.push(i);
    const nearest = dists.map((_, i) => i).sort((a, b) => dists[a]! - dists[b]!);
    const onScreen = (i: number): LabelRect | null => {
      ndc.copy(positions[i]!).project(cam);
      if (ndc.z < -1 || ndc.z > 1) return null; // behind the camera or past the far plane
      const w = labelWidthPx(texts[i]!);
      return { i, x: ((ndc.x + 1) / 2) * size.width - w / 2, y: ((1 - ndc.y) / 2) * size.height - LABEL_H_PX / 2, w, h: LABEL_H_PX };
    };
    const candidates: LabelRect[] = [];
    for (const i of [...order, ...nearest]) {
      if (candidates.some((c) => c.i === i)) continue;
      const r = onScreen(i);
      if (r) candidates.push(r);
      if (candidates.length >= NEAR_LABELS * 4 + 2) break;
    }
    const kept = merge.value > 0.6 ? pickLabels(candidates, NEAR_LABELS + order.length) : [];
    const shown = new Set(kept.map((r) => r.i));
    const tanHalf = Math.tan(THREE.MathUtils.degToRad(cam.fov) / 2);
    let maxPx = 0;
    markers.forEach((_, i) => {
      const g = groups.current[i];
      if (!g) return;
      g.visible = merge.value > 0.6; // object numbers appear once sightings have merged
      const perPx = (2 * dists[i]! * tanHalf) / Math.max(size.height, 1);
      g.scale.setScalar(perPx);
      g.quaternion.copy(cam.quaternion); // billboard
      const chip = chips.current[i];
      const dot = dots.current[i];
      const on = shown.has(i);
      if (chip) chip.visible = on;
      if (dot) dot.visible = !on;
      if (on) maxPx = Math.max(maxPx, labelWidthPx(texts[i]!), LABEL_H_PX);
    });
    const now = performance.now();
    if (now - last.current < STAMP_MS) return;
    last.current = now;
    const host = gl.domElement.closest<HTMLElement>("[data-testid='viewer']");
    if (host) {
      host.dataset.visibleLabels = String(shown.size);
      host.dataset.maxLabelPx = String(maxPx);
      host.dataset.labelRects = JSON.stringify(
        kept.map((r) => ({ id: markers[r.i]!.id, x: Math.round(r.x), y: Math.round(r.y), w: r.w, h: r.h })),
      );
    }
  });

  return (
    <>
      {markers.map((m, i) => {
        const w = labelWidthPx(texts[i]!);
        return (
          <group key={m.id} position={m.xyz} ref={(el) => void (groups.current[i] = el)}>
            <mesh ref={(el) => void (dots.current[i] = el)} renderOrder={10}>
              <circleGeometry args={[DOT_PX, 16]} />
              <meshBasicMaterial color={baseColor(m, outliers.has(m.id))} depthTest={false} transparent opacity={0.9} />
            </mesh>
            <group ref={(el) => void (chips.current[i] = el)} visible={false}>
              <mesh renderOrder={10}>
                <planeGeometry args={[w, LABEL_H_PX]} />
                <meshBasicMaterial color={outliers.has(m.id) ? "#86198f" : "#101b33"} transparent opacity={0.88} depthTest={false} />
              </mesh>
              <Text
                font={LABEL_FONT}
                characters="#0123456789"
                fontSize={LABEL_FONT_PX}
                color="#ffffff"
                anchorX="center"
                anchorY="middle"
                position={[0, 0, 0.01]}
                renderOrder={11}
                material-depthTest={false}
              >
                {texts[i]}
              </Text>
            </group>
          </group>
        );
      })}
    </>
  );
}
function Frustum({
  cam,
  depth,
  selected,
  onSelect,
}: {
  cam: CameraPose;
  depth: number;
  selected: boolean;
  onSelect: () => void;
}) {
  const corners = useMemo(() => frustumCorners(cam, depth), [cam, depth]);
  const color = selected ? "#f59e0b" : "#9aa4b8";
  const edges: Vec3[][] = [...corners.map((c) => [cam.center, c]), [...corners, ...corners.slice(0, 1)]];
  return (
    <group>
      {edges.map((pts, i) => (
        <Line key={i} points={pts} color={color} lineWidth={selected ? 1.6 : 0.7} />
      ))}
      <mesh
        position={cam.center}
        onClick={(e) => {
          e.stopPropagation();
          onSelect();
        }}
      >
        <sphereGeometry args={[depth * 0.12, 12, 8]} />
        <meshBasicMaterial color={color} />
      </mesh>
    </group>
  );
}

const FLIGHT_SECONDS = 0.9;

interface Flight {
  fromPos: THREE.Vector3;
  fromLook: THREE.Vector3;
  fromFov: number;
  pos: THREE.Vector3;
  look: THREE.Vector3;
  fov: number;
  t: number;
}

const easeInOut = (t: number) => (t < 0.5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2);

/** Flies the camera and orbit target to the last command (object, camera, top view, reset). */
/* r3f camera/controls are mutable by design; the react-hooks immutability rule does not apply. */
/* eslint-disable react-hooks/immutability */
function CameraRig({
  command,
  cameras,
  markers,
  center,
  radius,
  frame,
  reducedMotion,
}: {
  frame: ReturnType<typeof sceneFrame>;
  command: ViewCommand;
  cameras: CameraPose[];
  markers: MarkersDoc["markers"];
  center: Vec3;
  radius: number;
  reducedMotion: boolean;
}) {
  const camera = useThree((s) => s.camera) as THREE.PerspectiveCamera;
  const controls = useThree((s) => s.controls) as unknown as OrbitControlsImpl | null;
  const flight = useRef<Flight | null>(null);

  // Dragging or zooming takes over from a flight in progress.
  useEffect(() => {
    if (!controls) return;
    const cancel = () => {
      flight.current = null;
    };
    controls.addEventListener("start", cancel);
    return () => controls.removeEventListener("start", cancel);
  }, [controls]);

  useEffect(() => {
    const c = new THREE.Vector3(...center);
    const from = {
      fromPos: camera.position.clone(),
      fromLook: controls?.target.clone() ?? c.clone(),
      fromFov: camera.fov,
      t: 0,
    };
    let goal: { pos: THREE.Vector3; look: THREE.Vector3; fov: number } | null = null;
    if (command.kind === "reset") {
      goal = { pos: c.clone().add(viewOffset(frame, 1.4, 1.6, 1.1).multiplyScalar(radius)), look: c, fov: 50 };
    } else if (command.kind === "top") {
      goal = { pos: c.clone().add(viewOffset(frame, 0, 0.02, 2.8).multiplyScalar(radius)), look: c, fov: 50 };
    } else if (command.kind === "camera") {
      const cam = cameras.find((x) => x.view === command.id);
      if (cam) {
        const pos = new THREE.Vector3(...cam.center);
        const look = pos.clone().add(new THREE.Vector3(...cam.forward).multiplyScalar(pos.distanceTo(c)));
        goal = { pos, look, fov: cameraFovDeg(cam) };
      }
    } else if (command.kind === "object") {
      const m = markers.find((x) => x.id === command.id);
      if (m) {
        // Keep the viewing direction, centre on the object and move in closer.
        const look = new THREE.Vector3(...m.xyz);
        const offset = from.fromPos.clone().sub(from.fromLook);
        offset.setLength(THREE.MathUtils.clamp(offset.length(), radius * 0.7, radius * 1.3));
        goal = { pos: look.clone().add(offset), look, fov: 50 };
      }
    }
    flight.current = goal && { ...from, ...goal };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [command]);

  useFrame((_, dt) => {
    const f = flight.current;
    if (!f || !controls) return;
    // dt is capped so a stalled first frame does not skip the whole flight.
    f.t = reducedMotion ? 1 : Math.min(1, f.t + Math.min(dt, 0.05) / FLIGHT_SECONDS);
    const e = easeInOut(f.t);
    camera.position.lerpVectors(f.fromPos, f.pos, e);
    controls.target.lerpVectors(f.fromLook, f.look, e);
    camera.fov = THREE.MathUtils.lerp(f.fromFov, f.fov, e);
    camera.updateProjectionMatrix();
    controls.update();
    if (f.t >= 1) flight.current = null;
  });
  return null;
}

/* eslint-enable react-hooks/immutability */

function Ready({ onReady }: { onReady: (gl: THREE.WebGLRenderer) => void }) {
  const gl = useThree((s) => s.gl);
  useEffect(() => onReady(gl), [gl, onReady]);
  return null;
}

export default function Viewer(props: ViewerProps) {
  const { xyz, markers, cameras, rejected, showRejected, selectedObject, highlightObject, selectedCamera, showCameras } = props;
  const { center, radius } = useMemo(() => sceneBounds(xyz, markers), [xyz, markers]);
  const frame = useMemo(() => sceneFrame(cameras), [cameras]);
  // radius is half the scene diagonal, so 0.06 * radius is about 3% of the scene size.
  const frustumDepth = radius * 0.06;
  const lineObject = highlightObject ?? selectedObject;
  const lineMarker = markers.find((m) => m.id === lineObject);
  const lineViews = useMemo(
    () => (lineMarker ? [...new Set(lineMarker.members.map((id) => Number(id.split(":")[0])))] : []),
    [lineMarker],
  );
  const start = useMemo(
    () => new THREE.Vector3(...center).add(viewOffset(frame, 1.4, 1.6, 1.1).multiplyScalar(radius)).toArray(),
    [center, radius, frame],
  );

  return (
    <Canvas
      camera={{ position: start as Vec3, fov: 50, up: frame.up, near: 0.01, far: radius * 40 }}
      gl={{ preserveDrawingBuffer: true }}
      onPointerMissed={() => props.onSelectObject(null)}
    >
      <color attach="background" args={["#0e1424"]} />
      <Ready onReady={props.onReady} />
      <ambientLight intensity={0.9} />
      <directionalLight position={[3, -4, 6]} intensity={1.2} />
      <PointCloud xyz={props.xyz} rgb={props.rgb} maxPoints={props.maxPoints} />
      {markers.map((m) => (
        <Marker
          key={m.id}
          m={m}
          active={m.id === highlightObject}
          selected={m.id === selectedObject}
          dimmed={(highlightObject ?? selectedObject) !== null && m.id !== highlightObject && m.id !== selectedObject}
          reducedMotion={props.reducedMotion}
          merge={props.merge}
          outlier={props.outliers.has(m.id)}
          onSelect={() => props.onSelectObject(m.id)}
          onHover={(on) => props.onHoverObject(on ? m.id : null)}
        />
      ))}
      <Sightings detections={props.sightings} markers={markers} merge={props.merge} />
      <MarkerLabels markers={markers} selectedId={selectedObject} hoverId={props.hoverObject} outliers={props.outliers} merge={props.merge} />
      {showRejected &&
        rejected
          .filter((d) => d.xyz)
          .map((d) => (
            <mesh key={d.id} position={d.xyz as Vec3}>
              <sphereGeometry args={[Math.max((d.size ?? 0.2) / 2, 0.04), 12, 8]} />
              <meshStandardMaterial color="#dc2626" transparent opacity={0.25} />
            </mesh>
          ))}
      {cameras
        .filter((c) => showCameras || c.view === selectedCamera)
        .map((c) => (
        <Frustum
          key={c.view}
          cam={c}
          depth={frustumDepth}
          selected={c.view === selectedCamera}
          onSelect={() => props.onSelectCamera(c.view)}
        />
      ))}
      {lineMarker &&
        lineViews.map((v) => {
          const cam = cameras.find((c) => c.view === v);
          return cam ? (
            <Line key={v} points={[lineMarker.xyz as Vec3, cam.center]} color="#f59e0b" lineWidth={1.5} dashed dashSize={0.1} gapSize={0.06} />
          ) : null;
        })}
      <OrbitControls makeDefault enablePan={false} />
      <CameraRig
        command={props.command}
        cameras={cameras}
        markers={markers}
        center={center}
        radius={radius}
        frame={frame}
        reducedMotion={props.reducedMotion}
      />
    </Canvas>
  );
}
