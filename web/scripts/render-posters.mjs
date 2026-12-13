#!/usr/bin/env node
/**
 * Draw `public/demo/<scene>/poster.png` (3:2, 1200x800) from the scene's own committed files
 * (result.json cameras and objects, points.bin). Framed on the counted objects, so cards never
 * need to zoom or crop the picture in CSS. No server needed:
 *
 *   node scripts/render-posters.mjs [scene-id ...]
 */
import { existsSync, readFileSync, readdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";

import { chromium } from "@playwright/test";

const root = join(process.cwd(), "public", "demo");
const args = process.argv.slice(2);
const scenes = args.length
  ? args
  : readdirSync(root, { withFileTypes: true })
      .filter((e) => e.isDirectory() && existsSync(join(root, e.name, "manifest.json")))
      .map((e) => e.name);

const W = 1200;
const H = 800;
const FOV = 40;

const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = (a) => a.map((v) => v / (Math.hypot(...a) || 1));
const quantile = (v, q) => [...v].sort((a, b) => a - b)[Math.round(q * (v.length - 1))];

function frame(sceneId) {
  const dir = join(root, sceneId);
  const result = JSON.parse(readFileSync(join(dir, "result.json"), "utf8"));
  const buf = readFileSync(join(dir, "points.bin"));
  const n = buf.readUInt32LE(8);
  const xyz = (i) => [0, 1, 2].map((k) => buf.readFloatLE(12 + (i * 3 + k) * 4));
  const rgb = (i) => [0, 1, 2].map((k) => buf.readUInt8(12 + n * 12 + i * 3 + k));

  const objects = result.instances.map((o) => ({ xyz: o.xyz, merged: o.members.length > 1, size: o.size }));
  const center = [0, 1, 2].map((k) => quantile(objects.map((o) => o.xyz[k]), 0.5));
  // Upright axis from the cameras (image y points down).
  const up = norm(result.cameras.reduce((s, c) => sub(s, c.extrinsics[1].slice(0, 3)), [0, 0, 0]));
  // Look from where the photos were taken, raised a little.
  const centres = result.cameras.map((c) =>
    [0, 1, 2].map((j) => -c.extrinsics.slice(0, 3).reduce((s, r) => s + r[j] * r[3], 0)),
  );
  const toward = norm([0, 1, 2].map((k) => centres.reduce((s, c) => s + c[k], 0) / centres.length - center[k]));
  const dir3 = norm([0, 1, 2].map((k) => toward[k] + 0.35 * up[k]));
  const eye = center.map((v, k) => v + dir3[k] * 2.4);
  const fwd = norm(sub(center, eye));
  const right = norm(cross(fwd, up));
  const camUp = cross(right, fwd);
  const focal = H / 2 / Math.tan((FOV * Math.PI) / 360);
  const project = (X) => {
    const d = sub(X, eye);
    const z = dot(d, fwd);
    return z > 0.05 ? [(dot(d, right) * focal) / z, (-dot(d, camUp) * focal) / z, z] : null;
  };

  const objs = objects.flatMap((o) => {
    const p = project(o.xyz);
    return p ? [{ x: p[0], y: p[1], z: p[2], merged: o.merged, r: (o.size / 2) * (focal / p[2]) }] : [];
  });
  // Frame the bulk of the objects; a few depth outliers may fall outside.
  const span = (vals) => [quantile(vals, 0.03), quantile(vals, 0.97)];
  const [x0, x1] = span(objs.map((o) => o.x));
  const [y0, y1] = span(objs.map((o) => o.y));
  const scale = (objs.length < 20 ? 0.6 : 0.72) / Math.max((x1 - x0) / W, (y1 - y0) / H, 1e-6);
  const place = (x, y) => [W / 2 + (x - (x0 + x1) / 2) * scale, H / 2 + (y - (y0 + y1) / 2) * scale];

  const points = [];
  const stride = Math.max(1, Math.ceil(n / 40_000));
  for (let i = 0; i < n; i += stride) {
    const p = project(xyz(i));
    if (!p) continue;
    const [x, y] = place(p[0], p[1]);
    if (x > -8 && x < W + 8 && y > -8 && y < H + 8) points.push([x, y, p[2], ...rgb(i)]);
  }
  points.sort((a, b) => b[2] - a[2]);
  // A sparse scene (the synthetic one) needs bigger dots to read as surfaces.
  const dotPx = n < 10_000 ? 4.5 : 1.9;
  const zs = points.map((q) => q[2]);
  return {
    points,
    dotPx,
    zNear: quantile(zs, 0.05) ?? 0,
    zFar: quantile(zs, 0.95) ?? 1,
    objects: objs.map((o) => {
      const [x, y] = place(o.x, o.y);
      return { x, y, merged: o.merged, r: Math.min(14, Math.max(4.5, o.r * scale * 0.6)) };
    }),
  };
}

const browser = await chromium.launch();
try {
  const page = await browser.newPage();
  await page.setContent(`<canvas width="${W}" height="${H}"></canvas>`);
  for (const id of scenes) {
    const url = await page.evaluate(({ points, objects, dotPx, zNear, zFar, W, H }) => {
      const g = document.querySelector("canvas").getContext("2d");
      // Obsidian ground with a faint lift behind the subject, matching the site (#05070D).
      g.fillStyle = "#05070d";
      g.fillRect(0, 0, W, H);
      const lift = g.createRadialGradient(W / 2, H * 0.46, 0, W / 2, H * 0.46, W * 0.62);
      lift.addColorStop(0, "rgba(17,24,39,0.9)");
      lift.addColorStop(1, "rgba(5,7,13,0)");
      g.fillStyle = lift;
      g.fillRect(0, 0, W, H);
      // Depth fog: far points sink toward the ground colour, near points keep their photo colour.
      for (const [x, y, z, r, gr, b] of points) {
        const t = Math.min(1, Math.max(0, (z - zNear) / Math.max(zFar - zNear, 1e-6)));
        const keep = 0.95 - 0.6 * t;
        const mix = (c, ground) => Math.round(c * keep + ground * (1 - keep));
        g.fillStyle = `rgb(${mix(r, 5)},${mix(gr, 7)},${mix(b, 13)})`;
        g.beginPath();
        g.arc(x, y, dotPx, 0, 7);
        g.fill();
      }
      // Objects: merged (seen in 2+ photos) in emerald with a soft halo, seen-once in the optical accent.
      for (const o of objects) {
        if (o.merged) {
          const halo = g.createRadialGradient(o.x, o.y, o.r * 0.6, o.x, o.y, o.r * 2.6);
          halo.addColorStop(0, "rgba(52,211,153,0.35)");
          halo.addColorStop(1, "rgba(52,211,153,0)");
          g.fillStyle = halo;
          g.beginPath();
          g.arc(o.x, o.y, o.r * 2.6, 0, 7);
          g.fill();
        }
        g.beginPath();
        g.arc(o.x, o.y, o.r, 0, 7);
        g.fillStyle = o.merged ? "#34d399" : "rgba(142,174,255,0.6)";
        g.fill();
        g.lineWidth = 1.5;
        g.strokeStyle = o.merged ? "rgba(236,253,245,0.9)" : "rgba(5,7,13,0.6)";
        g.stroke();
      }
      const vignette = g.createRadialGradient(W / 2, H / 2, W * 0.32, W / 2, H / 2, W * 0.75);
      vignette.addColorStop(0, "rgba(5,7,13,0)");
      vignette.addColorStop(1, "rgba(5,7,13,0.85)");
      g.fillStyle = vignette;
      g.fillRect(0, 0, W, H);
      return document.querySelector("canvas").toDataURL("image/png");
    }, { ...frame(id), W, H });
    const out = join(root, id, "poster.png");
    writeFileSync(out, Buffer.from(url.split(",")[1], "base64"));
    console.log(`poster: ${out}`);
  }
} finally {
  await browser.close();
}
