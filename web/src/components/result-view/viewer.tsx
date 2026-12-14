"use client";

import { Html, Line, OrbitControls, Text } from "@react-three/drei";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import type { OrbitControls as OrbitControlsImpl } from "three-stdlib";

import {
  cameraFovDeg,
  establishingView,
  type Establishing,
  frustumCorners,
  lodStride,
  markerStatusColor,
  pickLabels,
  type LabelRect,
  objectLabel,
  framingBounds,
  sceneBounds,
  sceneFrame,
  type CameraPose,
  type Detection,
  type Vec3,
} from "@/lib/result-view/model";
import { sightingPlan, type MergeProgress } from "@/lib/result-view/merge";
import type { NextView } from "@/lib/result-view/live";
import type { ObjectProof } from "@/lib/result-view/proof";
import type { MarkersDoc } from "@/lib/schemas/result";
import {
  GHOST_COLOR,
  INLIER_COLOR,
  MERGED_COLOR,
  OUTLIER_COLOR,
  REJECTED_COLOR,
  SEEN_ONCE_COLOR,
  SIGHTING_COLOR,
} from "@/lib/result-view/palette";

/**
 * @react-three/fiber 9.8 still builds its frame clock from THREE.Clock, which three r183+ flags as
 * deprecated on every canvas. That notice is about the library, not this page, so it alone is
 * dropped; every other three.js message goes to the console unchanged.
 */
if (!THREE.getConsoleFunction()) {
  THREE.setConsoleFunction((level: string, message: string, ...params: unknown[]) => {
    if (level === "warn" && typeof message === "string" && message.includes("Clock: This module has been deprecated")) return;
    (console[level as "log" | "warn" | "error"] ?? console.log)(message, ...params);
  });
}

export type ViewCommand = { kind: "reset" | "top" | "camera" | "object" | "ghost"; id?: number; n: number };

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
  /** Objects passing the photo scrubber and failure lens; null draws all of them. */
  visible: ReadonlySet<number> | null;
  /** Photos 0..photos-1 are in play (the scrubber). */
  photos: number;
  /** Sightlines for the selected object; null when off or nothing is selected. */
  proof: ObjectProof | null;
  /** Suggested next photo, drawn as a ghost camera. */
  ghost: NextView | null;
  /** URL of the photo each camera took; drawn on its frustum as a translucent plane. */
  photoUrl?: (view: number) => string | null;
  onSelectObject: (id: number | null) => void;
  onHoverObject: (id: number | null) => void;
  onSelectCamera: (view: number) => void;
  onReady: (gl: THREE.WebGLRenderer) => void;
  /** Wheel and pinch zoom; off where the canvas sits inside a scrolling page. Default on. */
  enableZoom?: boolean;
  /** Most object numbers drawn at once. Default NEAR_LABELS. */
  maxLabels?: number;
  /** Photo planes drawn this many times further from their camera. Default 1. */
  frustumScale?: number;
  /**
   * Open every camera's photo plane. Off by default: only the photos that saw the focused object
   * (and its first refused candidate) open, so twelve overlapping planes never clutter the view.
   */
  allPhotos?: boolean;
  /** A slow establishing orbit (the home simulation). */
  autoRotate?: boolean;
  /** Drag to orbit. Default true. */
  interactive?: boolean;
  /** Refused candidates drawn for the focused object. Default 3; 0 hides them. */
  refusalsShown?: number;
  /** Brighten every camera node (the simulation's Capture beat). */
  camerasLit?: boolean;
  /** Pulse the focused object's sightlines (the simulation's active step). Ignored under reduced motion. */
  pulseRays?: boolean;
  /** Stop rendering (the canvas is off screen). */
  paused?: boolean;
  /** Pixels of the canvas's right edge covered by a panel: the view centres on what is left. */
  insetRight?: number;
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

/** The sRGB electro-optical transfer function (three no longer exports one). */
const srgbToLinear = (c: number) => (c < 0.04045 ? c * 0.0773993808 : Math.pow(c * 0.9478672986 + 0.0521327014, 2.4));

/**
 * The reconstruction's points in their photo colours. Points under `ground` (a height along an up
 * vector) are drawn at reduced brightness so the canopy, not the mulch, carries the picture; none
 * are removed or moved.
 */
function PointCloud({ xyz, rgb, maxPoints, ground }: Pick<ViewerProps, "xyz" | "rgb" | "maxPoints"> & { ground?: { origin: Vec3; up: Vec3; level: number } }) {
  const geometry = useMemo(() => {
    const n = xyz.length / 3;
    const stride = lodStride(n, maxPoints);
    const m = Math.ceil(n / stride);
    const pos = new Float32Array(m * 3);
    const col = new Float32Array(m * 3);
    for (let i = 0, j = 0; i < n; i += stride, j++) {
      let dim = 1;
      if (ground) {
        const h =
          ((xyz[i * 3] ?? 0) - ground.origin[0]) * ground.up[0] +
          ((xyz[i * 3 + 1] ?? 0) - ground.origin[1]) * ground.up[1] +
          ((xyz[i * 3 + 2] ?? 0) - ground.origin[2]) * ground.up[2];
        if (h < ground.level) dim = 0.32;
      }
      for (let k = 0; k < 3; k++) {
        pos[j * 3 + k] = xyz[i * 3 + k] ?? 0;
        // Photo colours are sRGB; the renderer works in linear light.
        col[j * 3 + k] = srgbToLinear((rgb[i * 3 + k] ?? 0) / 255) * dim;
      }
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    g.setAttribute("color", new THREE.BufferAttribute(col, 3));
    return g;
  }, [xyz, rgb, maxPoints, ground]);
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
      <pointsMaterial ref={mat} size={0.05} sizeAttenuation color={SIGHTING_COLOR} map={dot} alphaTest={0.2} transparent depthWrite={false} />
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
  const mat = useRef<THREE.MeshBasicMaterial>(null);
  const base = dimmed ? 0.18 : active || selected ? 1 : 0.9;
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
  const color = selected ? SELECTED_COLOR : active ? ACTIVE_COLOR : baseColor(m, outlier);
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
        {/* Invisible pick target at the object's real size; the visible core stays small and crisp. */}
        <sphereGeometry args={[Math.max(m.size / 2, 0.05), 16, 12]} />
        {/* material.visible=false: never drawn, still raycast. */}
        <meshBasicMaterial visible={false} />
        <mesh scale={active || selected ? 1.6 : 1}>
          <sphereGeometry args={[Math.min(Math.max(m.size * 0.16, 0.012), 0.04), 20, 14]} />
          <meshBasicMaterial ref={mat} color={color} toneMapped={false} transparent depthWrite={false} opacity={base} />
        </mesh>
      </mesh>
    </group>
  );
}

const SELECTED_COLOR = "#ffffff";
const ACTIVE_COLOR = "#8eaeff";

/** Resting colour of an object: wrong place > possibly moving > merged (emerald) > seen once (slate). */
function baseColor(m: MarkersDoc["markers"][number], outlier: boolean): string {
  if (outlier) return OUTLIER_COLOR;
  // Possibly moving keeps its colour. Low detector confidence does not: on the FruitNeRF trees every
  // object scores under the cut, so it would paint the whole scene one colour and hide merged vs once.
  if (m.possibly_moving) return markerStatusColor(m);
  return m.members.length === 1 ? SEEN_ONCE_COLOR : MERGED_COLOR;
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
  maxLabels = NEAR_LABELS,
}: {
  markers: MarkersDoc["markers"];
  selectedId: number | null;
  hoverId: number | null;
  outliers: Set<number>;
  merge: MergeProgress;
  maxLabels?: number;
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
      if (candidates.length >= maxLabels * 4 + 2) break;
    }
    const kept = merge.value > 0.6 ? pickLabels(candidates, maxLabels + order.length) : [];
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
              <meshBasicMaterial color={baseColor(m, outliers.has(m.id))} depthTest={false} transparent opacity={0.95} toneMapped={false} />
            </mesh>
            <group ref={(el) => void (chips.current[i] = el)} visible={false}>
              <mesh renderOrder={10}>
                <planeGeometry args={[w, LABEL_H_PX]} />
                <meshBasicMaterial color={outliers.has(m.id) ? "#701a75" : "#0b101b"} transparent opacity={0.9} depthTest={false} />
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
/** A camera's photo as a translucent plane at the end of its frustum; brightens on hover and selection. */
function PhotoPlane({ corners, url, lit }: { corners: Vec3[]; url: string; lit: boolean }) {
  const [tex, setTex] = useState<THREE.Texture | null>(null);
  useEffect(() => {
    let live = true;
    let loaded: THREE.Texture | null = null;
    new THREE.TextureLoader().load(url, (t) => {
      t.colorSpace = THREE.SRGBColorSpace;
      t.anisotropy = 4;
      loaded = t;
      if (live) setTex(t);
      else t.dispose();
    });
    return () => {
      live = false;
      loaded?.dispose();
    };
  }, [url]);
  const geometry = useMemo(() => {
    // Corners run top-left, top-right, bottom-right, bottom-left in image space.
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(corners.flat()), 3));
    g.setAttribute("uv", new THREE.BufferAttribute(new Float32Array([0, 1, 1, 1, 1, 0, 0, 0]), 2));
    g.setIndex([0, 3, 1, 1, 3, 2]);
    return g;
  }, [corners]);
  useEffect(() => () => geometry.dispose(), [geometry]);
  if (!tex) return null;
  return (
    <mesh geometry={geometry} renderOrder={2}>
      <meshBasicMaterial map={tex} transparent opacity={lit ? 0.97 : 0.72} side={THREE.DoubleSide} depthWrite={false} toneMapped={false} />
    </mesh>
  );
}

const FRUSTUM_COLOR = "#7c8aa1";
const FRUSTUM_LIT = "#8eaeff";

function Frustum({
  cam,
  depth,
  selected,
  photo,
  onSelect,
  dot,
}: {
  cam: CameraPose;
  depth: number;
  /** Radius of the camera-centre dot. */
  dot: number;
  selected: boolean;
  photo: string | null;
  onSelect: () => void;
}) {
  const [hover, setHover] = useState(false);
  const corners = useMemo(() => frustumCorners(cam, depth), [cam, depth]);
  const lit = selected || hover;
  const color = lit ? FRUSTUM_LIT : FRUSTUM_COLOR;
  // One segments line per frustum (centre to each corner, then the image rectangle): one draw call, not five.
  const segments = useMemo(
    () => [...corners.flatMap((c) => [cam.center, c]), ...corners.flatMap((c, i) => [c, corners[(i + 1) % 4]!])],
    [cam.center, corners],
  );
  const pick = {
    onClick: (e: { stopPropagation: () => void }) => {
      e.stopPropagation();
      onSelect();
    },
    onPointerOver: (e: { stopPropagation: () => void }) => {
      e.stopPropagation();
      setHover(true);
      document.body.style.cursor = "pointer";
    },
    onPointerOut: () => {
      setHover(false);
      document.body.style.cursor = "";
    },
  };
  return (
    <group>
      <Line points={segments} segments color={color} lineWidth={lit ? 1.6 : 0.8} transparent opacity={lit ? 1 : 0.55} />
      {photo && (
        <group {...pick}>
          <PhotoPlane corners={corners} url={photo} lit={lit} />
        </group>
      )}
      <mesh position={cam.center} {...pick}>
        <sphereGeometry args={[dot, 12, 8]} />
        <meshBasicMaterial color={color} toneMapped={false} />
      </mesh>
    </group>
  );
}

/** A camera as a small crisp node, its photo closed: a diamond that brightens on hover. */
function CameraNode({ cam, size, lit, onSelect }: { cam: CameraPose; size: number; lit: boolean; onSelect: () => void }) {
  const [hover, setHover] = useState(false);
  const on = lit || hover;
  return (
    <mesh
      position={cam.center}
      onClick={(e) => {
        e.stopPropagation();
        onSelect();
      }}
      onPointerOver={(e) => {
        e.stopPropagation();
        setHover(true);
        document.body.style.cursor = "pointer";
      }}
      onPointerOut={() => {
        setHover(false);
        document.body.style.cursor = "";
      }}
    >
      <octahedronGeometry args={[size * (on ? 1.35 : 1), 0]} />
      <meshBasicMaterial color={on ? FRUSTUM_LIT : FRUSTUM_COLOR} toneMapped={false} transparent opacity={on ? 1 : 0.85} />
    </mesh>
  );
}

/** The ring the photos were taken along, with a faint leader from each camera down to it. */
function OrbitRing({ ring, cameras, lit }: { ring: Establishing["ring"]; cameras: CameraPose[]; lit: boolean }) {
  const { circle, leaders } = useMemo(() => {
    const up = new THREE.Vector3(...ring.up);
    const c = new THREE.Vector3(...ring.center);
    const seed = Math.abs(up.z) < 0.9 ? new THREE.Vector3(0, 0, 1) : new THREE.Vector3(1, 0, 0);
    const a = new THREE.Vector3().crossVectors(up, seed).normalize();
    const b = new THREE.Vector3().crossVectors(a, up).normalize();
    const circle: Vec3[] = [];
    for (let i = 0; i <= 128; i++) {
      const t = (i / 128) * Math.PI * 2;
      circle.push(c.clone().addScaledVector(a, Math.cos(t) * ring.radius).addScaledVector(b, Math.sin(t) * ring.radius).toArray() as Vec3);
    }
    const leaders: Vec3[] = [];
    for (const cam of cameras) {
      const p = new THREE.Vector3(...cam.center);
      const foot = p.clone().addScaledVector(up, -p.clone().sub(c).dot(up));
      leaders.push(cam.center, foot.toArray() as Vec3);
    }
    return { circle, leaders };
  }, [ring, cameras]);
  return (
    <group>
      <Line points={circle} color={lit ? FRUSTUM_LIT : FRUSTUM_COLOR} lineWidth={lit ? 1.4 : 1} transparent opacity={lit ? 0.75 : 0.32} />
      {leaders.length > 0 && <Line points={leaders} segments color={FRUSTUM_COLOR} lineWidth={0.8} transparent opacity={0.22} />}
    </group>
  );
}

const REFUSED_COLOR = REJECTED_COLOR;
/** Refused candidates drawn per object; the panel lists the same ones. */
const REFUSED_DRAWN = 3;

function PxLabel({ at, text, color }: { at: Vec3; text: string; color: string }) {
  return (
    <Html position={at} center zIndexRange={[5, 0]} style={{ pointerEvents: "none" }}>
      <span
        data-testid="ray-label"
        style={{ color, borderColor: color }}
        className="whitespace-nowrap rounded-full border bg-[#05070d]/90 px-1.5 py-px text-[11px] font-medium tabular-nums backdrop-blur-sm"
      >
        {text}
      </span>
    </Html>
  );
}

/**
 * Lines from each observing camera to the triangulated centroid (solid), and to the best refused
 * candidates (dashed red: camera to where that sighting lifted to, then to the centroid).
 */
function Sightlines({ proof, cameras, refusals = REFUSED_DRAWN, pulse = false }: { proof: ObjectProof; cameras: CameraPose[]; refusals?: number; pulse?: boolean }) {
  const byView = new Map(cameras.map((c) => [c.view, c]));
  const group = useRef<THREE.Group>(null);
  // Pulse: line width and opacity breathe together, written to the line materials per frame.
  useFrame(({ clock }) => {
    group.current?.traverse((o) => {
      const m = (o as THREE.Mesh).material as (THREE.Material & { linewidth?: number }) | undefined;
      if (!m || m.linewidth === undefined) return;
      const base = (o.userData.baseWidth ??= m.linewidth) as number;
      const k = pulse ? 0.5 + 0.5 * Math.sin(clock.elapsedTime * 5) : 0;
      m.linewidth = base * (1 + 0.7 * k);
      m.opacity = pulse ? 0.55 + 0.45 * k : 1;
    });
  });
  const along = (from: Vec3, to: Vec3, t: number): Vec3 => [0, 1, 2].map((k) => from[k]! + (to[k]! - from[k]!) * t) as Vec3;
  return (
    <group ref={group}>
      {proof.observations.map((o, i) => {
        const cam = byView.get(o.view);
        if (!cam) return null;
        return (
          <group key={o.det}>
            <Line points={[cam.center, proof.centroid]} color={INLIER_COLOR} lineWidth={2} transparent />
            {o.errorPx !== null && <PxLabel at={along(cam.center, proof.centroid, 0.3 + (i % 3) * 0.12)} text={`${o.errorPx.toFixed(1)} px`} color={INLIER_COLOR} />}
          </group>
        );
      })}
      {proof.refusals.slice(0, refusals).map((r, i) => {
        const cam = byView.get(r.otherView);
        if (!cam || !r.otherXyz) return null;
        return (
          <group key={r.other}>
            <Line points={[cam.center, r.otherXyz, proof.centroid]} color={REFUSED_COLOR} lineWidth={1.2} dashed dashSize={0.04} gapSize={0.025} transparent />
            <PxLabel at={along(cam.center, r.otherXyz, 0.3 + i * 0.22)} text={`refused ${r.reprojectionPx.toFixed(0)} px`} color={REFUSED_COLOR} />
          </group>
        );
      })}
      <mesh position={proof.centroid} renderOrder={12}>
        <sphereGeometry args={[0.012, 16, 12]} />
        <meshBasicMaterial color="#ffffff" depthTest={false} toneMapped={false} />
      </mesh>
    </group>
  );
}

/** A dashed frustum where the next photo would be taken, with the object centre it looks at. */
function GhostCamera({ ghost, like, depth }: { ghost: NextView; like: CameraPose; depth: number }) {
  const corners = useMemo(() => {
    const forward = new THREE.Vector3(...ghost.target).sub(new THREE.Vector3(...ghost.center)).normalize();
    const right = new THREE.Vector3().crossVectors(forward, new THREE.Vector3(...like.up)).normalize();
    const up = new THREE.Vector3().crossVectors(right, forward);
    return frustumCorners({ ...like, center: ghost.center, forward: forward.toArray() as Vec3, up: up.toArray() as Vec3 }, depth * 2);
  }, [ghost, like, depth]);
  const edges: Vec3[][] = [...corners.map((c) => [ghost.center, c]), [...corners, ...corners.slice(0, 1)]];
  return (
    <group>
      {edges.map((pts, i) => (
        <Line key={i} points={pts} color={GHOST_COLOR} lineWidth={1.8} dashed dashSize={0.04} gapSize={0.025} />
      ))}
      <PxLabel at={ghost.center} text="next photo (suggested)" color={GHOST_COLOR} />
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
  ghost,
  proof,
  establish,
}: {
  establish: (aspect: number) => Establishing;
  proof: ObjectProof | null;
  ghost: NextView | null;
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
      const e = establish(camera.aspect);
      goal = { pos: new THREE.Vector3(...e.position), look: new THREE.Vector3(...e.target), fov: e.fov };
    } else if (command.kind === "top") {
      goal = { pos: c.clone().add(viewOffset(frame, 0, 0.02, 2.8).multiplyScalar(radius)), look: c, fov: 50 };
    } else if (command.kind === "camera") {
      const cam = cameras.find((x) => x.view === command.id);
      if (cam) {
        const pos = new THREE.Vector3(...cam.center);
        const look = pos.clone().add(new THREE.Vector3(...cam.forward).multiplyScalar(pos.distanceTo(c)));
        goal = { pos, look, fov: cameraFovDeg(cam) };
      }
    } else if (command.kind === "ghost" && ghost) {
      // Step back from the ghost along its own line of sight so its frustum stays in frame.
      const look = new THREE.Vector3(...ghost.target);
      const pos = new THREE.Vector3(...ghost.center).sub(look).multiplyScalar(1.6).add(look).addScaledVector(new THREE.Vector3(...frame.up), radius * 0.3);
      goal = { pos, look, fov: 50 };
    } else if (command.kind === "object") {
      const m = markers.find((x) => x.id === command.id);
      const rayCams = proof && proof.id === command.id ? cameras.filter((x) => proof.views.includes(x.view)) : [];
      if (m && rayCams.length) {
        // Stand to the side of the sightlines, far enough back to hold the object and its cameras.
        const points = [new THREE.Vector3(...m.xyz), ...rayCams.map((x) => new THREE.Vector3(...x.center))];
        const look = new THREE.Box3().setFromPoints(points).getCenter(new THREE.Vector3());
        const reach = Math.max(...points.map((p) => p.distanceTo(look)));
        const ray = points[1]!.clone().sub(points[0]!).normalize();
        const up = new THREE.Vector3(...frame.up);
        const sideways = new THREE.Vector3().crossVectors(ray, up).normalize();
        if (sideways.dot(from.fromPos.clone().sub(from.fromLook)) < 0) sideways.negate();
        const dir = sideways.addScaledVector(up, 0.45).normalize();
        const distance = (reach * 1.35) / Math.tan(THREE.MathUtils.degToRad(25)) / Math.min(1, camera.aspect);
        goal = { pos: look.clone().addScaledVector(dir, distance), look, fov: 50 };
      } else if (m) {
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

/** Shifts the projection centre left of a panel that covers the canvas's right edge. */
function ViewInset({ right }: { right: number }) {
  const camera = useThree((s) => s.camera) as THREE.PerspectiveCamera;
  const size = useThree((s) => s.size);
  useEffect(() => {
    if (right > 0 && right < size.width * 0.6) camera.setViewOffset(size.width + right, size.height, right, 0, size.width, size.height);
    else camera.clearViewOffset();
    camera.updateProjectionMatrix();
  }, [camera, right, size.width, size.height]);
  return null;
}

function Ready({ onReady }: { onReady: (gl: THREE.WebGLRenderer) => void }) {
  const gl = useThree((s) => s.gl);
  useEffect(() => onReady(gl), [gl, onReady]);
  return null;
}

export default function Viewer(props: ViewerProps) {
  const { xyz, markers, cameras, rejected, showRejected, selectedObject, highlightObject, selectedCamera, showCameras } = props;
  const { radius } = useMemo(() => sceneBounds(xyz, markers), [xyz, markers]);
  const view = useMemo(() => framingBounds(xyz, markers), [xyz, markers]);
  const { visible, photos, proof, ghost } = props;
  const shownMarkers = useMemo(() => (visible ? markers.filter((m) => visible.has(m.id)) : markers), [markers, visible]);
  const shownSightings = useMemo(
    () => props.sightings.filter((d) => d.view < photos && (!visible || (d.objectId !== null && visible.has(d.objectId)))),
    [props.sightings, photos, visible],
  );
  /** Cameras that observe or were refused by the selected object are drawn even when cameras are hidden. */
  const refusalsShown = props.refusalsShown ?? REFUSED_DRAWN;
  const proofViews = useMemo(
    () => new Set(proof ? [...proof.views, ...proof.refusals.slice(0, refusalsShown).map((r) => r.otherView)] : []),
    [proof, refusalsShown],
  );
  /** Photo planes that open: the focused object's kept photos and its first refused candidate. */
  const planeViews = useMemo(
    () => new Set(proof ? [...proof.views, ...proof.refusals.slice(0, Math.min(1, refusalsShown)).map((r) => r.otherView)] : []),
    [proof, refusalsShown],
  );
  const frame = useMemo(() => sceneFrame(cameras), [cameras]);
  // radius is half the scene diagonal, so 0.06 * radius is about 3% of the scene size.
  const frustumDepth = radius * 0.1 * (props.frustumScale ?? 1);
  const lineObject = highlightObject ?? selectedObject;
  const lineMarker = markers.find((m) => m.id === lineObject);
  const lineViews = useMemo(
    () => (lineMarker ? [...new Set(lineMarker.members.map((id) => Number(id.split(":")[0])))] : []),
    [lineMarker],
  );
  const est = useMemo(() => establishingView(cameras, markers), [cameras, markers]);
  const ground = useMemo(() => ({ origin: est.target, up: est.ring.up, level: est.groundLevel }), [est]);
  const establish = useMemo(() => (aspect: number) => establishingView(cameras, markers, 38, aspect), [cameras, markers]);

  return (
    <Canvas
      camera={{ position: est.position, fov: est.fov, up: frame.up, near: 0.01, far: radius * 40 }}
      gl={{ preserveDrawingBuffer: true }}
      dpr={[1, 1.5]}
      frameloop={props.paused ? "never" : "always"}
      onPointerMissed={() => props.onSelectObject(null)}
    >
      <color attach="background" args={["#05070d"]} />
      <fog attach="fog" args={["#05070d", radius * 1.8, radius * 6]} />
      <Ready onReady={props.onReady} />
      <ViewInset right={props.insetRight ?? 0} />
      <ambientLight intensity={0.9} />
      <directionalLight position={[3, -4, 6]} intensity={1.2} />
      <PointCloud xyz={props.xyz} rgb={props.rgb} maxPoints={props.maxPoints} ground={ground} />
      {shownMarkers.map((m) => (
        <Marker
          key={m.id}
          m={m}
          active={m.id === highlightObject}
          selected={m.id === selectedObject}
          dimmed={ghost !== null || ((highlightObject ?? selectedObject) !== null && m.id !== highlightObject && m.id !== selectedObject)}
          reducedMotion={props.reducedMotion}
          merge={props.merge}
          outlier={props.outliers.has(m.id)}
          onSelect={() => props.onSelectObject(m.id)}
          onHover={(on) => props.onHoverObject(on ? m.id : null)}
        />
      ))}
      <Sightings key={shownSightings.length} detections={shownSightings} markers={markers} merge={props.merge} />
      {/* Keyed by count: the label pass keeps refs by index. */}
      <MarkerLabels key={`labels-${shownMarkers.length}`} markers={shownMarkers} selectedId={selectedObject} hoverId={props.hoverObject} outliers={props.outliers} merge={props.merge} maxLabels={props.maxLabels ?? 0} />
      {showRejected &&
        rejected
          .filter((d) => d.xyz)
          .map((d) => (
            <mesh key={d.id} position={d.xyz as Vec3}>
              <sphereGeometry args={[Math.max((d.size ?? 0.2) / 2, 0.04), 12, 8]} />
              <meshStandardMaterial color={REJECTED_COLOR} transparent opacity={0.3} />
            </mesh>
          ))}
      {showCameras && <OrbitRing ring={est.ring} cameras={cameras.filter((c) => c.view < photos)} lit={props.camerasLit ?? false} />}
      {cameras
        .filter((c) => (c.view < photos && (showCameras || proofViews.has(c.view))) || c.view === selectedCamera)
        .map((c) =>
          props.allPhotos || planeViews.has(c.view) || c.view === selectedCamera ? (
            <Frustum
              key={c.view}
              cam={c}
              depth={frustumDepth}
              dot={radius * 0.006}
              photo={props.photoUrl?.(c.view) ?? null}
              selected={c.view === selectedCamera || (proof?.views.includes(c.view) ?? false)}
              onSelect={() => props.onSelectCamera(c.view)}
            />
          ) : (
            <CameraNode key={c.view} cam={c} size={est.ring.radius * 0.016} lit={props.camerasLit ?? false} onSelect={() => props.onSelectCamera(c.view)} />
          ),
        )}
      {proof && <Sightlines proof={proof} cameras={cameras} refusals={refusalsShown} pulse={(props.pulseRays ?? false) && !props.reducedMotion} />}
      {ghost && cameras[0] && <GhostCamera ghost={ghost} like={cameras[0]} depth={frustumDepth} />}
      {!proof &&
        lineMarker &&
        lineViews.map((v) => {
          const cam = cameras.find((c) => c.view === v);
          return cam ? (
            <Line key={v} points={[lineMarker.xyz as Vec3, cam.center]} color={INLIER_COLOR} lineWidth={1.5} dashed dashSize={0.1} gapSize={0.06} />
          ) : null;
        })}
      <OrbitControls
        makeDefault
        enablePan={false}
        enableZoom={props.enableZoom ?? true}
        enableRotate={props.interactive ?? true}
        autoRotate={props.autoRotate ?? false}
        autoRotateSpeed={0.5}
        maxPolarAngle={Math.PI * 0.6}
        target={est.target}
      />
      <CameraRig
        command={props.command}
        cameras={cameras}
        markers={markers}
        center={view.center}
        radius={view.radius}
        frame={frame}
        reducedMotion={props.reducedMotion}
        ghost={ghost}
        proof={proof}
        establish={establish}
      />
    </Canvas>
  );
}
