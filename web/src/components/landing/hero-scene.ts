/**
 * The WebGL side of the home hero, in plain three.js so one animation loop owns everything.
 * `render(p)` draws the frame for scroll progress `p`; it holds no clock of its own.
 */
import * as THREE from "three";

import type { HeroData } from "@/lib/hero/data";
import { FRUSTUM_DEPTH, HERO_FOV, clamp01, heroView, imagePlane, orbit, ramp, type Vec3 } from "@/lib/hero/math";
import { parsePoints } from "@/lib/schemas/points";

const BG = "#0e1424";

const v = (a: Vec3) => new THREE.Vector3(a[0], a[1], a[2]);

function softDot(): THREE.CanvasTexture {
  const c = document.createElement("canvas");
  c.width = c.height = 64;
  const g = c.getContext("2d")!;
  const grad = g.createRadialGradient(32, 32, 0, 32, 32, 32);
  grad.addColorStop(0, "rgba(255,255,255,1)");
  grad.addColorStop(0.6, "rgba(255,255,255,0.95)");
  grad.addColorStop(1, "rgba(255,255,255,0)");
  g.fillStyle = grad;
  g.fillRect(0, 0, 64, 64);
  return new THREE.CanvasTexture(c);
}

export interface HeroRenderer {
  render: (p: number, drag: number) => void;
  resize: () => void;
  dispose: () => void;
}

export function createHeroRenderer(canvas: HTMLCanvasElement, data: HeroData, onAsset: () => void): HeroRenderer {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: "high-performance" });
  const coarse = window.matchMedia("(pointer: coarse)").matches;
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, coarse ? 1.5 : 2));
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(BG);
  const camera = new THREE.PerspectiveCamera(HERO_FOV, 1, 0.02, 40);
  camera.up.copy(v(data.up));
  const disposables: { dispose: () => void }[] = [renderer];
  const keep = <T extends { dispose: () => void }>(x: T) => (disposables.push(x), x);
  const dot = keep(softDot());
  let disposed = false;

  const points = (positions: number[], color: THREE.ColorRepresentation | Float32Array, size: number, order: number) => {
    const geo = keep(new THREE.BufferGeometry());
    geo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(positions), 3));
    const perVertex = color instanceof Float32Array;
    if (perVertex) geo.setAttribute("color", new THREE.BufferAttribute(color, 3));
    const mat = keep(
      new THREE.PointsMaterial({
        size,
        map: dot,
        transparent: true,
        depthWrite: false,
        alphaTest: 0.05,
        vertexColors: perVertex,
        color: perVertex ? 0xffffff : (color as THREE.ColorRepresentation),
      }),
    );
    const obj = new THREE.Points(geo, mat);
    obj.renderOrder = order;
    obj.frustumCulled = false;
    scene.add(obj);
    return { obj, geo, mat };
  };

  // Scene points arrive after the frame is already on screen.
  let cloud: ReturnType<typeof points> | null = null;
  void fetch(`${data.base}/points.bin`)
    .then((r) => (r.ok ? r.arrayBuffer() : Promise.reject(new Error(String(r.status)))))
    .then((buf) => {
      if (disposed) return;
      const { xyz, rgb } = parsePoints(buf);
      const col = new Float32Array(rgb.length);
      const c = new THREE.Color();
      for (let i = 0; i < rgb.length; i += 3) {
        c.setRGB(rgb[i]! / 255, rgb[i + 1]! / 255, rgb[i + 2]! / 255, THREE.SRGBColorSpace);
        col.set([c.r, c.g, c.b], i);
      }
      cloud = points(Array.from(xyz), col, 0.014, 0);
      onAsset();
    })
    .catch(() => {}); // Without points the cameras and sightlines still tell the story.

  const objects = points(data.objects.flat(), "#8ea2ff", 0.022, 2);
  const merged = points(data.merged.flatMap((m) => m.xyz), "#4d6bff", 0.085, 4);
  // Second looks: start at their own lifted 3D position and slide into the object.
  const fromXyz = data.merged.flatMap((m) => m.sightings.flat());
  const toXyz = data.merged.flatMap((m) => m.sightings.flatMap(() => m.xyz));
  const sightings = points(fromXyz, "#ffc14d", 0.05, 5);

  const camByView = new Map(data.cameras.map((c) => [c.view, c]));
  const rays = data.merged.flatMap((m) => m.views.map((view) => ({ from: v(camByView.get(view)!.center), to: v(m.xyz) })));
  const rayGeo = keep(new THREE.BufferGeometry());
  rayGeo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(rays.length * 6), 3));
  const rayMat = keep(new THREE.LineBasicMaterial({ color: "#ffc14d", transparent: true, depthWrite: false }));
  const rayLines = new THREE.LineSegments(rayGeo, rayMat);
  rayLines.frustumCulled = false;
  scene.add(rayLines);

  const planes = data.cameras.map((cam, i) => {
    const plane = imagePlane(cam, FRUSTUM_DEPTH);
    const geo = keep(new THREE.PlaneGeometry(1, 1));
    const mat = keep(new THREE.MeshBasicMaterial({ color: "#2a3352", side: THREE.DoubleSide, transparent: true }));
    const mesh = new THREE.Mesh(geo, mat);
    const border = new THREE.LineSegments(keep(new THREE.EdgesGeometry(geo)), keep(new THREE.LineBasicMaterial({ color: "#c3cbe0", transparent: true })));
    mesh.add(border);
    scene.add(mesh);
    new THREE.TextureLoader().load(data.thumbs[i]!, (tex) => {
      if (disposed) return tex.dispose();
      tex.colorSpace = THREE.SRGBColorSpace;
      keep(tex);
      mat.map = tex;
      mat.color.set("#ffffff");
      mat.needsUpdate = true;
      onAsset();
    });
    const basis = new THREE.Matrix4().makeBasis(v(plane.right), v(plane.up), v(plane.right).cross(v(plane.up)));
    const edges = keep(new THREE.BufferGeometry().setFromPoints(plane.corners.flatMap((c) => [v(cam.center), v(c)])));
    const edgeMat = keep(new THREE.LineBasicMaterial({ color: "#8b96b5", transparent: true, depthWrite: false }));
    scene.add(new THREE.LineSegments(edges, edgeMat));
    return {
      mesh,
      edgeMat,
      home: { pos: v(plane.mid), quat: new THREE.Quaternion().setFromRotationMatrix(basis), scale: new THREE.Vector3(plane.w, plane.h, 1) },
    };
  });

  /** Stage-shape correction: a little closer on wide stages. */
  let zoom = 1;
  let deck: { pos: THREE.Vector3; quat: THREE.Quaternion; scale: THREE.Vector3 }[] = [];
  /** The opening hand of photos: fanned out, facing the first viewpoint, sized to the stage. */
  const layoutDeck = () => {
    const eye = v(heroView(data, 0).position);
    const center = v(data.center);
    const look = new THREE.Matrix4().lookAt(eye, center, v(data.up));
    const quat = new THREE.Quaternion().setFromRotationMatrix(look);
    const right = new THREE.Vector3(1, 0, 0).applyQuaternion(quat);
    const up = new THREE.Vector3(0, 1, 0).applyQuaternion(quat);
    const toward = new THREE.Vector3(0, 0, 1).applyQuaternion(quat);
    const dist = 1.15;
    const viewH = 2 * dist * Math.tan(THREE.MathUtils.degToRad(HERO_FOV) / 2);
    const viewW = viewH * camera.aspect;
    const w = Math.min(viewW * 0.4, viewH * 0.62);
    const h = w / 1.48;
    const n = data.cameras.length;
    const cols = 4;
    const rows = Math.ceil(n / cols);
    deck = data.cameras.map((_, i) => {
      const col = i % cols;
      const row = Math.floor(i / cols);
      const x = (col - (cols - 1) / 2) * Math.min(w * 0.72, (viewW * 0.94 - w) / (cols - 1));
      const y = ((rows - 1) / 2 - row) * Math.min(h * 0.82, (viewH * 0.92 - h) / (rows - 1));
      const tilt = ((i % 3) - 1) * 0.05 + (col - 1.5) * -0.025;
      const pos = eye
        .clone()
        .addScaledVector(toward, -dist + i * 0.004)
        .addScaledVector(right, x)
        .addScaledVector(up, y);
      return { pos, quat: quat.clone().multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), tilt)), scale: new THREE.Vector3(w, h, 1) };
    });
  };

  const resize = () => {
    const { clientWidth: w, clientHeight: h } = canvas;
    if (!w || !h) return;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    // Narrow stages need a wider view to keep the camera ring inside the frame.
    camera.fov = w / h < 1 ? THREE.MathUtils.radToDeg(2 * Math.atan(Math.tan(THREE.MathUtils.degToRad(HERO_FOV) / 2) / (w / h) ** 0.85)) : HERO_FOV;
    zoom = w / h < 1 ? 1 : 0.9;
    camera.updateProjectionMatrix();
    layoutDeck();
  };
  resize();

  const render = (p: number, drag: number) => {
    const view = heroView(data, p);
    camera.position.copy(v(orbit(data, view.azimuth + drag, view.elevation, view.distance * zoom)));
    camera.lookAt(v(data.center));

    planes.forEach((pl, i) => {
      const t = ramp(p, 0.07 + i * 0.008, 0.27 + i * 0.008);
      const from = deck[i]!;
      pl.mesh.position.lerpVectors(from.pos, pl.home.pos, t);
      pl.mesh.quaternion.slerpQuaternions(from.quat, pl.home.quat, t);
      pl.mesh.scale.lerpVectors(from.scale, pl.home.scale, t);
      (pl.mesh.material as THREE.MeshBasicMaterial).opacity = 1 - 0.25 * ramp(p, 0.5, 0.65);
      pl.edgeMat.opacity = 0.7 * ramp(t, 0.55, 1);
    });

    const reveal = ramp(p, 0.14, 0.36);
    if (cloud) cloud.mat.opacity = reveal * (0.9 - 0.45 * ramp(p, 0.48, 0.62));
    objects.mat.opacity = ramp(p, 0.72, 0.86) * 0.95;

    const shoot = ramp(p, 0.44, 0.66);
    const arr = rayGeo.getAttribute("position").array as Float32Array;
    rays.forEach((r, i) => {
      // Staggered so the sightlines read one after another.
      const t = clamp01(shoot * 1.6 - (i / rays.length) * 0.6);
      arr.set([r.from.x, r.from.y, r.from.z, r.from.x + (r.to.x - r.from.x) * t, r.from.y + (r.to.y - r.from.y) * t, r.from.z + (r.to.z - r.from.z) * t], i * 6);
    });
    rayGeo.getAttribute("position").needsUpdate = true;
    rayMat.opacity = 0.85 * ramp(p, 0.43, 0.47) * (1 - 0.55 * ramp(p, 0.8, 0.95));

    const slide = ramp(p, 0.62, 0.76);
    const s = sightings.geo.getAttribute("position").array as Float32Array;
    for (let i = 0; i < s.length; i++) s[i] = fromXyz[i]! + (toXyz[i]! - fromXyz[i]!) * slide;
    sightings.geo.getAttribute("position").needsUpdate = true;
    sightings.mat.opacity = ramp(p, 0.4, 0.5) * (1 - ramp(p, 0.72, 0.8));
    merged.mat.opacity = ramp(p, 0.66, 0.76);

    renderer.render(scene, camera);
  };

  return {
    render,
    resize,
    dispose: () => {
      disposed = true;
      for (const d of disposables) d.dispose();
    },
  };
}
