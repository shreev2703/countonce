#!/usr/bin/env node
/**
 * The hero's film grain: one small static tile of luminance noise, drawn as a repeating background
 * at ~4% opacity. A pre-rendered tile costs nothing per frame, unlike a live SVG feTurbulence filter
 * over an animated canvas.
 *
 *   node scripts/make-grain.mjs   ->  public/hero/grain.png
 */
import { join } from "node:path";

import sharp from "sharp";

const N = 160;
const px = Buffer.alloc(N * N * 2);
let seed = 7;
const rand = () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296);
for (let i = 0; i < N * N; i++) {
  // Grey value with a little gaussian spread, alpha so the tile adds and removes light.
  const g = (rand() + rand() + rand()) / 3;
  px[i * 2] = g > 0.5 ? 255 : 0;
  px[i * 2 + 1] = Math.round(Math.abs(g - 0.5) * 2 * 255);
}
await sharp(px, { raw: { width: N, height: N, channels: 2 } }).png({ compressionLevel: 9 }).toFile(join(process.cwd(), "public", "hero", "grain.png"));
console.log("public/hero/grain.png");
