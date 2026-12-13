#!/usr/bin/env node
/**
 * Sharper photos for the FruitNeRF demo scenes: `public/demo/<scene>/photos/frame_XXXX.webp`,
 * 1024 px wide. The 3D view textures each camera with its photo, and the crop dock zooms into
 * single detections, both of which need more than the 160 px thumbs.
 *
 * The photos are picked exactly as scripts/build_demo.py `_stage_photos` picked them (every
 * `len // n`-th source file, sorted), and each one is checked against the committed thumb so a
 * mismatch fails loudly instead of showing the wrong photo at a camera. Needs the FruitNeRF dataset
 * under ../data/fruitnerf (CC BY 4.0, attribution shown on every page that uses the photos):
 *
 *   node scripts/export-demo-photos.mjs [tree-number ...]
 */
import { existsSync, mkdirSync, readFileSync, readdirSync } from "node:fs";
import { join } from "node:path";

import sharp from "sharp";

const DATA = process.env.FRUITNERF_DIR ?? join(process.cwd(), "..", "data", "fruitnerf", "FruitNeRF_Dataset");
const WIDTH = 1024;
/** Mean absolute grey-level difference at 32x21 above which a photo is not the thumb's photo. */
const MAX_DIFF = 16;

const small = (input) => sharp(input).resize(32, 21, { fit: "fill" }).greyscale().raw().toBuffer();

for (const n of process.argv.slice(2).length ? process.argv.slice(2).map(Number) : [1, 2, 3]) {
  const scene = `fruitnerf-tree-${String(n).padStart(2, "0")}`;
  const dir = join(process.cwd(), "public", "demo", scene);
  const src = join(DATA, `tree_${String(n).padStart(2, "0")}`, "images");
  if (!existsSync(src) || !existsSync(dir)) {
    console.log(`${scene}: skipped (no ${existsSync(src) ? dir : src})`);
    continue;
  }
  const manifest = JSON.parse(readFileSync(join(dir, "manifest.json"), "utf8"));
  const frames = manifest.frames;
  const files = readdirSync(src)
    .filter((f) => /\.(jpe?g|png)$/i.test(f))
    .sort();
  const step = Math.max(1, Math.floor(files.length / frames.length));
  const picked = files.filter((_, i) => i % step === 0).slice(0, frames.length);
  mkdirSync(join(dir, "photos"), { recursive: true });
  for (const [i, frame] of frames.entries()) {
    const file = join(src, picked[i]);
    const [a, b] = await Promise.all([small(file), small(join(dir, "thumbs", `${frame}.jpg`))]);
    let d = 0;
    for (let k = 0; k < a.length; k++) d += Math.abs(a[k] - b[k]);
    d /= a.length;
    if (d > MAX_DIFF) throw new Error(`${scene} ${frame}: ${picked[i]} differs from the thumb (mean ${d.toFixed(1)})`);
    await sharp(file).rotate().resize({ width: WIDTH }).webp({ quality: 66, effort: 6 }).toFile(join(dir, "photos", `${frame}.webp`));
    console.log(`${scene} ${frame} <- ${picked[i]} (diff ${d.toFixed(1)})`);
  }
}
