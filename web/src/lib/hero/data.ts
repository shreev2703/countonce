/**
 * Server-side data for the home hero, all from one committed demo run
 * (`public/demo/fruitnerf-tree-01/`: result.json, comparison.json, manifest.json, points.bin).
 */
import { readFileSync } from "node:fs";
import { join } from "node:path";

import { buildCameras, sceneFrame, type CameraPose } from "@/lib/result-view/model";
import { loadDemoSceneServer } from "@/lib/result-view/demo-server";
import { buildProofs, photoCounts } from "@/lib/result-view/proof";
import { parsePoints } from "@/lib/schemas/points";

import type { Vec3 } from "./math";

export const HERO_SCENE = "fruitnerf-tree-01";

export interface HeroData {
  sceneId: string;
  base: string;
  thumbs: string[];
  cameras: CameraPose[];
  up: Vec3;
  side: Vec3;
  back: Vec3;
  /** Median object position; the point the camera orbits. */
  center: Vec3;
  /** Every counted object. */
  objects: Vec3[];
  /** Objects seen in two or more photos: the ones that were actually merged. */
  merged: { id: number; xyz: Vec3; views: number[]; sightings: Vec3[] }[];
  sightings: number;
  unique: number;
  sum: number;
  hand: number | null;
  photos: number;
}

const median = (v: number[]) => [...v].sort((a, b) => a - b)[Math.floor(v.length / 2)] ?? 0;

export function loadHeroData(): HeroData {
  const scene = loadDemoSceneServer(HERO_SCENE);
  const { result, comparison, manifest } = scene;
  const cameras = buildCameras(result);
  const { up, side, back } = sceneFrame(cameras);
  const proofs = buildProofs(result);
  const det = new Map(result.detections.map((d) => [d.id, d]));
  const counts = photoCounts(result, comparison, manifest.gt_count);
  return {
    sceneId: HERO_SCENE,
    base: scene.base,
    thumbs: manifest.frames.map((f) => `${scene.base}/thumbs/${f}.jpg`),
    cameras,
    up,
    side,
    back,
    center: [0, 1, 2].map((k) => median(result.instances.map((i) => i.xyz[k as 0 | 1 | 2]))) as Vec3,
    objects: result.instances.map((i) => [...i.xyz] as Vec3),
    merged: result.instances
      .filter((i) => proofs.get(i.id)!.views.length >= 2)
      .map((i) => ({
        id: i.id,
        xyz: [...i.xyz] as Vec3,
        views: proofs.get(i.id)!.views,
        sightings: i.members.flatMap((m) => (det.get(m)?.xyz ? [det.get(m)!.xyz as Vec3] : [])),
      })),
    sightings: result.instances.reduce((n, i) => n + i.members.length, 0),
    unique: result.instances.length,
    sum: counts.perPhoto.reduce((a, b) => a + b, 0),
    hand: counts.hand,
    photos: cameras.length,
  };
}

/** Evenly strided subsample of the run's point cloud, for the static SVG frame. */
export function loadHeroPoints(max: number): { xyz: Vec3; color: string }[] {
  const buf = readFileSync(join(process.cwd(), "public", "demo", HERO_SCENE, "points.bin"));
  const { xyz, rgb } = parsePoints(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength) as ArrayBuffer);
  const n = xyz.length / 3;
  const stride = Math.max(1, Math.ceil(n / max));
  const out: { xyz: Vec3; color: string }[] = [];
  for (let i = 0; i < n; i += stride) {
    out.push({
      xyz: [xyz[i * 3]!, xyz[i * 3 + 1]!, xyz[i * 3 + 2]!],
      color: `rgb(${rgb[i * 3]},${rgb[i * 3 + 1]},${rgb[i * 3 + 2]})`,
    });
  }
  return out;
}
