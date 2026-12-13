#!/usr/bin/env node
/**
 * Reticle track for the landing film's HUD: where the apples are in every frame of the
 * pre-extracted sequences (public/hero/frames-{desktop,mobile}), so the scroll-synced reticles sit
 * on the fruit as the film pushes in. Plain colour segmentation and nearest-neighbour tracking, no
 * model: the film is an atmospheric intro and these marks are decoration over it, not detections
 * from the CountOnce pipeline (the hero caption says so).
 *
 *   node scripts/extract-hero-hud.mjs   ->  public/hero/hud.json
 *
 * Output: per sequence, `frames[i]` is a list of [track, x, y, r], all in 0..1 of the frame
 * (r as a share of the frame width), sorted so the first entries are the steadiest tracks.
 */
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

import sharp from "sharp";

const HERO = join(process.cwd(), "public", "hero");
const manifest = JSON.parse(readFileSync(join(HERO, "hero-manifest.json"), "utf8"));
const MAX_PER_FRAME = 14;
const MIN_TRACK = 10;

async function blobs(file, W) {
  const { data, info } = await sharp(file).resize({ width: W }).removeAlpha().raw().toBuffer({ resolveWithObject: true });
  const { width: w, height: h } = info;
  const red = new Uint8Array(w * h);
  for (let i = 0; i < w * h; i++) {
    const r = data[i * 3];
    const g = data[i * 3 + 1];
    const b = data[i * 3 + 2];
    red[i] = r > 95 && r > 1.45 * g && r > 1.3 * b ? 1 : 0;
  }
  const seen = new Uint8Array(w * h);
  const out = [];
  for (let s = 0; s < w * h; s++) {
    if (!red[s] || seen[s]) continue;
    const stack = [s];
    seen[s] = 1;
    let n = 0;
    let sx = 0;
    let sy = 0;
    let x0 = w;
    let x1 = 0;
    let y0 = h;
    let y1 = 0;
    while (stack.length) {
      const p = stack.pop();
      const x = p % w;
      const y = (p / w) | 0;
      n++;
      sx += x;
      sy += y;
      x0 = Math.min(x0, x);
      x1 = Math.max(x1, x);
      y0 = Math.min(y0, y);
      y1 = Math.max(y1, y);
      for (const q of [p - 1, p + 1, p - w, p + w]) {
        if (q < 0 || q >= w * h || seen[q] || !red[q]) continue;
        if (Math.abs((q % w) - x) > 1) continue;
        seen[q] = 1;
        stack.push(q);
      }
    }
    const bw = x1 - x0 + 1;
    const bh = y1 - y0 + 1;
    // Roughly round and filled: apples, not leaf edges or reflections.
    if (n < 10 || bw / bh > 2.2 || bh / bw > 2.2 || n / (bw * bh) < 0.38) continue;
    out.push({ x: (sx / n + 0.5) / w, y: (sy / n + 0.5) / h, r: (Math.sqrt(n / Math.PI) * 1.18) / w, n });
  }
  return out;
}

async function track(seq, W) {
  const tracks = [];
  for (let i = 0; i < seq.count; i++) {
    const file = join(process.cwd(), "public", seq.pattern.replace("{i}", String(i).padStart(4, "0")));
    const found = (await blobs(file, W)).sort((a, b) => b.n - a.n).slice(0, 40);
    const taken = new Set();
    for (const t of tracks) {
      const last = t.pts.at(-1);
      if (i - last.i > 3) continue;
      let best = -1;
      let bd = Infinity;
      found.forEach((b, j) => {
        if (taken.has(j)) return;
        const d = Math.hypot(b.x - last.x, (b.y - last.y) * (seq.height / seq.width));
        if (d < Math.max(2.2 * last.r, 0.012) && d < bd) {
          bd = d;
          best = j;
        }
      });
      if (best >= 0) {
        taken.add(best);
        t.pts.push({ i, ...found[best] });
      }
    }
    found.forEach((b, j) => taken.has(j) || tracks.push({ pts: [{ i, ...b }] }));
  }
  const kept = tracks
    .filter((t) => t.pts.length >= MIN_TRACK)
    .map((t) => ({ ...t, weight: t.pts.length * Math.sqrt(t.pts.reduce((s, p) => s + p.n, 0) / t.pts.length) }))
    .sort((a, b) => b.weight - a.weight);
  const frames = Array.from({ length: seq.count }, () => []);
  kept.forEach((t, id) => {
    for (let k = 0; k < t.pts.length; k++) {
      const a = t.pts[k];
      const b = t.pts[k + 1];
      frames[a.i].push([id, a.x, a.y, a.r]);
      // Fill short gaps linearly so a reticle does not blink.
      if (b) for (let f = a.i + 1; f < b.i; f++) {
        const u = (f - a.i) / (b.i - a.i);
        frames[f].push([id, a.x + (b.x - a.x) * u, a.y + (b.y - a.y) * u, a.r + (b.r - a.r) * u]);
      }
    }
  });
  const round = (v) => Math.round(v * 10000) / 10000;
  return frames.map((f) =>
    f
      .sort((a, b) => a[0] - b[0])
      .slice(0, MAX_PER_FRAME)
      .map(([id, x, y, r]) => [id, round(x), round(y), round(r)]),
  );
}

const out = {
  note: "Colour-segmented apple positions in the atmospheric hero film (decoration, not pipeline output). scripts/extract-hero-hud.mjs",
  desktop: await track(manifest.desktop, 400),
  mobile: await track(manifest.mobile, 320),
};
writeFileSync(join(HERO, "hud.json"), JSON.stringify(out));
const per = (fs) => fs.map((f) => f.length);
console.log("desktop", per(out.desktop).join(" "));
console.log("mobile", per(out.mobile).join(" "));
