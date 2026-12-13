"use client";

/**
 * The landing film, scrubbed by scroll, with a spatial HUD drawn in sync over it.
 *
 * A 400vh runway holds a sticky full-bleed <canvas> that draws a pre-extracted WebP sequence
 * (scripts/extract-hero-frames.sh). The poster paints first as a plain <img>; frames then stream in
 * by stride (8, 4, 2, 1) so scrubbing is live within a second and sharpens as the rest arrive.
 * Position eases toward the scroll target with a frame-rate independent lerp, and the two frames
 * either side of it are cross-faded, so notched wheels feel as smooth as trackpads.
 *
 * The HUD is drawn on the same canvas, from the same playhead, so it can never drift off the film:
 * reticles lock onto the apples (positions from scripts/extract-hero-hud.mjs, colour segmentation of
 * the film itself), duplicate sightings slide together along sightlines and turn emerald, and a
 * glass readout ticks through the real run's numbers. Four text beats, one visible at a time.
 *
 * The film and its reticles are an atmospheric intro, not pipeline output; the caption says so, and
 * the readout names the real run its numbers come from.
 *
 * Reduced motion: no scroll runway. The hero is one screen with an instant scrub slider that drives
 * the same film, HUD and beats with no easing, plus a "Play scroll film" pill that opts into the
 * scroll runway for this tab (sessionStorage, never across sessions).
 */
import Link from "next/link";
import { useEffect, useRef, useSyncExternalStore, type ReactNode } from "react";

import hud from "../../../public/hero/hud.json";
import manifest from "../../../public/hero/hero-manifest.json";

interface Sequence {
  pattern: string;
  count: number;
  width: number;
  height: number;
}

/** [track id, x, y, r]: apple centre and radius as shares of the frame (r of its width). */
type Reticle = [number, number, number, number];

export interface CinemaFacts {
  photos: number;
  sightings: number;
  unique: number;
  sum: number;
  hand: number | null;
}

const PORTRAIT = "(max-aspect-ratio: 1/1)";
const REDUCED = "(prefers-reduced-motion: reduce)";
const GROUND = manifest.ground;
/** The film plays over this share of the runway, then holds its last frame under the final beat. */
const FILM_SHARE = 0.92;
/** Lerp factor per 60 Hz frame. */
const EASE = 0.12;
const BEATS = 4;
const CONCURRENCY = 6;
const STEPS = ["Capture", "Detect", "Merge", "Explore"] as const;
/** sessionStorage key for a reduced-motion visitor who chose to play the film. */
export const MOTION_KEY = "countonce:hero-motion";
const MOTION_EVENT = "countonce:hero-motion";

const INK = "244,246,250";
const EMERALD = "52,211,153";
const OPTIC = "142,174,255";

function readOptIn(): boolean {
  try {
    return sessionStorage.getItem(MOTION_KEY) === "on";
  } catch {
    return false; // Storage can be blocked; the scrubbable still is the safe default.
  }
}
function writeOptIn(on: boolean) {
  try {
    if (on) sessionStorage.setItem(MOTION_KEY, "on");
    else sessionStorage.removeItem(MOTION_KEY);
  } catch {
    // Ignore: without storage the choice cannot be kept.
  }
  window.dispatchEvent(new Event(MOTION_EVENT));
}
function subscribeOptIn(onChange: () => void) {
  window.addEventListener(MOTION_EVENT, onChange);
  return () => window.removeEventListener(MOTION_EVENT, onChange);
}
function subscribeReduced(onChange: () => void) {
  const m = window.matchMedia(REDUCED);
  m.addEventListener("change", onChange);
  return () => m.removeEventListener("change", onChange);
}

const clamp01 = (x: number) => Math.min(1, Math.max(0, x));
const smooth = (a: number, b: number, x: number) => {
  const t = clamp01((x - a) / (b - a));
  return t * t * (3 - 2 * t);
};
const frameUrl = (seq: Sequence, i: number) => seq.pattern.replace("{i}", String(i).padStart(4, "0"));
const pad2 = (n: number) => String(n).padStart(2, "0");

/**
 * Load order: every 8th frame (plus the last, so the whole runway is covered), then every 4th, 2nd
 * and the rest, each pass skipping what is already queued.
 */
export function loadOrder(count: number): number[] {
  const seen = new Set<number>();
  const out: number[] = [];
  const add = (i: number) => {
    if (i < count && !seen.has(i)) {
      seen.add(i);
      out.push(i);
    }
  };
  for (const stride of [8, 4, 2, 1]) {
    for (let i = 0; i < count; i += stride) {
      add(i);
      if (i === 0 && stride === 8) add(count - 1);
    }
  }
  return out;
}

/** Opacity and lift of beat `i` at runway progress `p`: one beat at a time, with a dark gap between. */
export function beatState(i: number, p: number): { opacity: number; y: number } {
  const t = p * BEATS - i;
  const fadeIn = i === 0 ? 1 : smooth(0.02, 0.16, t);
  const fadeOut = i === BEATS - 1 ? 1 : 1 - smooth(0.84, 0.98, t);
  const opacity = Math.min(fadeIn, fadeOut);
  const y = (1 - fadeIn) * 18 - (1 - fadeOut) * 18;
  return { opacity, y };
}

/**
 * What the readout shows at progress `p`: the photos and a sightings counter that ticks up through
 * beat 2, then the merge collapsing sightings into objects through beat 3. Null outside those beats.
 */
export function telemetry(p: number, f: Pick<CinemaFacts, "photos" | "sightings" | "unique">): { label: string; main: string; delta: string | null } | null {
  if (p < 0.24 || p > 0.77) return null;
  const merged = f.sightings - f.unique;
  if (p < 0.5) {
    const n = Math.round(f.sightings * smooth(0.26, 0.45, p));
    return { label: "Detect", main: `${f.photos} views · ${n} raw sightings`, delta: null };
  }
  const m = Math.round(merged * smooth(0.53, 0.66, p));
  return { label: "Merge", main: `${f.sightings} sightings → ${f.sightings - m} unique 3D objects`, delta: `−${m} merged` };
}

/**
 * Where the frame is drawn inside a W x H box (CSS pixels); mirrors the .cinema-poster CSS. Landscape
 * cover-fits the film and slides it right so the copy owns the left third; the exposed left edge is
 * feathered into the ground. Portrait floats a width-led crop in the upper half, feathered top and bottom.
 */
function placement(W: number, H: number, seq: Sequence, portrait: boolean) {
  if (portrait) {
    const dw = Math.min(1.12 * W, 0.56 * H);
    const dh = (dw * seq.height) / seq.width;
    return { dx: (W - dw) / 2, dy: 0.3 * H - dh / 2, dw, dh, portrait };
  }
  const s = Math.max(W / seq.width, H / seq.height);
  const dw = seq.width * s;
  const dh = seq.height * s;
  return { dx: (W - dw) / 2 + 0.2 * W, dy: (H - dh) / 2, dw, dh, portrait };
}
type Placement = ReturnType<typeof placement>;

/** Corner brackets of a square reticle of half-size `r`. */
function brackets(ctx: CanvasRenderingContext2D, x: number, y: number, r: number) {
  const k = Math.max(3, r * 0.42);
  ctx.beginPath();
  for (const [sx, sy] of [
    [-1, -1],
    [1, -1],
    [1, 1],
    [-1, 1],
  ] as const) {
    ctx.moveTo(x + sx * r, y + sy * (r - k));
    ctx.lineTo(x + sx * r, y + sy * r);
    ctx.lineTo(x + sx * (r - k), y + sy * r);
  }
  ctx.stroke();
}

/** A quadratic sightline from a camera to a target, drawn up to `t` of its length. */
function sightline(ctx: CanvasRenderingContext2D, from: [number, number], to: [number, number], lift: number, t: number) {
  const cx = (from[0] + to[0]) / 2;
  const cy = Math.min(from[1], to[1]) - lift;
  ctx.beginPath();
  ctx.moveTo(from[0], from[1]);
  const n = 28;
  for (let i = 1; i <= Math.ceil(n * t); i++) {
    const u = Math.min(i / n, t);
    const a = (1 - u) * (1 - u);
    const b = 2 * (1 - u) * u;
    const c = u * u;
    ctx.lineTo(a * from[0] + b * cx + c * to[0], a * from[1] + b * cy + c * to[1]);
  }
  ctx.stroke();
}

/**
 * The HUD over one film frame at progress `p`. Every mark is a function of `p` and the frame's own
 * reticle list, so scrubbing backwards plays everything in reverse.
 */
function drawHud(ctx: CanvasRenderingContext2D, g: Placement, dets: Reticle[], p: number, W: number, H: number, photos: number) {
  const show = smooth(0.24, 0.3, p) * (1 - smooth(0.73, 0.79, p));
  if (show < 0.002 || !dets.length) return;
  const merge = smooth(0.53, 0.66, p);
  const cams = smooth(0.49, 0.55, p) * (1 - smooth(0.71, 0.77, p));
  // Keep clear of the progress rail (right edge) and the copy (bottom left, or below the film on portrait).
  const list = dets
    .filter(([, x, y]) => {
      const cx = g.dx + x * g.dw;
      const cy = g.dy + y * g.dh;
      return g.portrait ? cy < H * 0.5 : cx < W - 190 && !(cx < W * 0.56 && cy > H * 0.42);
    })
    .slice(0, g.portrait ? 9 : 12);
  const view = (id: number, k: number) => pad2(((id * 5 + k * 7) % photos) + 1);
  const font = g.portrait ? 9 : 10;
  ctx.font = `500 ${font}px ui-monospace, SFMono-Regular, Menlo, monospace`;
  ctx.textBaseline = "middle";

  // Three of the twelve cameras, set along the bottom edge of the film, for the beat-3 sightlines.
  const camY = Math.min(H * (g.portrait ? 0.52 : 0.7), g.dy + g.dh * 0.92);
  const camX = g.portrait ? [0.16, 0.5, 0.84].map((f) => f * W) : [0.6, 0.72, 0.84].map((f) => f * W);
  const camPts = camX.map((x) => [x, camY] as [number, number]);

  let dupIndex = 0;
  list.forEach(([id, x, y, r], i) => {
    const lock = smooth(0.26 + i * 0.011, 0.31 + i * 0.011, p);
    if (lock <= 0) return;
    const cx = g.dx + x * g.dw;
    const cy = g.dy + y * g.dh;
    const rad = Math.max(g.portrait ? 6 : 8, r * g.dw * 1.4);
    const R = rad * (1 + (1 - lock) * 1.6);
    const a = show * lock;
    const dup = id % 3 === 0 && dupIndex < 5;
    const k = dup ? dupIndex++ : -1;

    if (dup) {
      // Sightlines from two cameras converge on the object as the duplicates merge.
      const arc = smooth(0.5 + k * 0.016, 0.6 + k * 0.016, p) * cams;
      if (arc > 0.01) {
        ctx.save();
        ctx.lineWidth = 1;
        ctx.shadowColor = `rgba(${EMERALD},0.9)`;
        ctx.shadowBlur = 8;
        for (const c of [camPts[k % 3]!, camPts[(k + 1) % 3]!]) {
          const grad = ctx.createLinearGradient(c[0], c[1], cx, cy);
          grad.addColorStop(0, `rgba(${EMERALD},${0.08 * arc})`);
          grad.addColorStop(1, `rgba(${EMERALD},${0.85 * arc})`);
          ctx.strokeStyle = grad;
          sightline(ctx, c, [cx, cy], H * 0.12 + k * 10, arc);
        }
        ctx.restore();
      }
      // The second sighting of the same apple, from another photo, slides into the first.
      const off = (1 - merge) * rad * 1.15;
      if (off > 0.4) {
        const ang = id * 2.39996;
        const gx = cx + Math.cos(ang) * off;
        const gy = cy + Math.sin(ang) * off;
        ctx.setLineDash([2, 3]);
        ctx.lineWidth = 1;
        ctx.strokeStyle = `rgba(${OPTIC},${0.85 * a * (1 - merge)})`;
        brackets(ctx, gx, gy, R * 0.92);
        ctx.setLineDash([]);
        if (k < 4) {
          ctx.fillStyle = `rgba(${OPTIC},${0.9 * a * (1 - merge)})`;
          ctx.fillText(`V${view(id, 1)}`, gx + R + 4, gy + R * 0.6);
        }
      }
    }

    const done = dup ? merge : 0;
    const rgb = done > 0.5 ? EMERALD : INK;
    ctx.lineWidth = dup && done > 0.5 ? 1.5 : 1;
    ctx.strokeStyle = `rgba(${rgb},${(dup ? 0.95 : 0.72) * a})`;
    brackets(ctx, cx, cy, R);
    if (dup && done > 0.02) {
      ctx.save();
      ctx.shadowColor = `rgba(${EMERALD},0.95)`;
      ctx.shadowBlur = 10;
      ctx.fillStyle = `rgba(${EMERALD},${a * done})`;
      ctx.beginPath();
      ctx.arc(cx, cy, 2.6, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
      // One pulse ring as the two sightings become one object.
      const pulse = smooth(0.6 + k * 0.012, 0.7 + k * 0.012, p);
      if (pulse > 0 && pulse < 1) {
        ctx.strokeStyle = `rgba(${EMERALD},${0.45 * (1 - pulse) * a})`;
        ctx.beginPath();
        ctx.arc(cx, cy, R * (0.9 + pulse * 0.55), 0, Math.PI * 2);
        ctx.stroke();
      }
    }
    if (i < (g.portrait ? 5 : 8)) {
      ctx.fillStyle = `rgba(${done > 0.5 ? EMERALD : INK},${0.82 * a})`;
      ctx.fillText(done > 0.5 ? "1 OBJ" : `V${view(id, 0)}`, cx + R + 4, cy - R * 0.6);
    }
  });

  if (cams > 0.01) {
    camPts.forEach(([x, y], i) => {
      ctx.strokeStyle = `rgba(${OPTIC},${0.95 * cams})`;
      ctx.fillStyle = `rgba(11,16,27,${0.9 * cams})`;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(x - 9, y + 7);
      ctx.lineTo(x - 5, y - 4);
      ctx.lineTo(x + 5, y - 4);
      ctx.lineTo(x + 9, y + 7);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = `rgba(${INK},${0.95 * cams})`;
      ctx.fillText(`CAM ${pad2([2, 7, 11][i]!)}`, x + 13, y + 2);
    });
  }
}

function Beat({ n, eyebrow, children }: { n: number; eyebrow: string; children: ReactNode }) {
  return (
    <div data-beat={n} className="cinema-beat" inert={n !== 0}>
      <p className="eyebrow cinema-eyebrow">
        <span className="tabular text-optic">0{n + 1}</span>
        <span aria-hidden className="cinema-eyebrow-rule" />
        {eyebrow}
      </p>
      {children}
    </div>
  );
}

export function CinemaHero({ facts, workbenchHref, stageHref }: { facts: CinemaFacts; workbenchHref: string; stageHref: string }) {
  const track = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const copy = useRef<HTMLDivElement>(null);
  const rail = useRef<HTMLSpanElement>(null);
  const vrail = useRef<HTMLSpanElement>(null);
  const counter = useRef<HTMLSpanElement>(null);
  const pill = useRef<HTMLDivElement>(null);
  const scrub = useRef<HTMLInputElement>(null);
  const scrubTo = useRef<((p: number) => void) | null>(null);
  const optIn = useSyncExternalStore(subscribeOptIn, readOptIn, () => false);
  const reduced = useSyncExternalStore(subscribeReduced, () => window.matchMedia(REDUCED).matches, () => false);
  const scrubMode = reduced && !optIn;

  const toggleMotion = () => {
    // Turning the film off collapses the runway; keep the visitor on the hero rather than mid-page.
    if (optIn && track.current && track.current.getBoundingClientRect().top < 0) window.scrollTo({ top: 0 });
    writeOptIn(!optIn);
  };

  useEffect(() => {
    // Hydration renders with the server snapshot (motion allowed) before the real preference is
    // read; skip that pass so a reduced-motion visitor never starts the frame download.
    if (!scrubMode && window.matchMedia(REDUCED).matches && !readOptIn()) return;

    const el = canvas.current;
    const root = track.current;
    if (!el || !root) return;
    const ctx = el.getContext("2d", { alpha: false });
    if (!ctx) return;
    const counterEl = counter.current;
    const railEl = rail.current;
    const vrailEl = vrail.current;
    const pillEl = pill.current;
    const scrubEl = scrub.current;
    const pillMain = pillEl?.querySelector<HTMLElement>("[data-main]");
    const pillLabel = pillEl?.querySelector<HTMLElement>("[data-label]");
    const pillDelta = pillEl?.querySelector<HTMLElement>("[data-delta]");
    const steps = Array.from(root.parentElement?.querySelectorAll<HTMLElement>("[data-step]") ?? []);

    const portraitQ = window.matchMedia(PORTRAIT);
    let portrait = portraitQ.matches;
    let seq: Sequence = portrait ? manifest.mobile : manifest.desktop;
    let dets = (portrait ? hud.mobile : hud.desktop) as Reticle[][];
    let frames: (HTMLImageElement | null)[] = new Array(seq.count).fill(null);
    let generation = 0;
    let loading = false;
    let alive = true;
    let W = 0;
    let H = 0;
    let target = 0;
    let current = 0;
    // The film has its own playhead in frame units. It eases toward the nearest whole frame, so it
    // cross-fades while moving but always comes to rest on one crisp frame, never a double exposure.
    let film = 0;
    let filmTarget = 0;
    let raf = 0;
    let last = 0;
    let drawn = -1;
    const beats = Array.from(copy.current?.querySelectorAll<HTMLElement>("[data-beat]") ?? []);

    const progress = () => {
      const r = root.getBoundingClientRect();
      const run = root.offsetHeight - window.innerHeight;
      return run > 0 ? clamp01(-r.top / run) : 0;
    };

    const nearest = (i: number) => {
      for (let d = 0; d < frames.length; d++) {
        if (frames[i - d]) return i - d;
        if (frames[i + d]) return i + d;
      }
      return -1;
    };

    const framePos = (p: number) => Math.round(clamp01(p / FILM_SHARE) * (seq.count - 1));

    const paint = (pos: number) => {
      const i0 = Math.floor(pos);
      const a = nearest(i0);
      if (a < 0) return;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.globalAlpha = 1;
      ctx.fillStyle = GROUND;
      ctx.fillRect(0, 0, W, H);
      const g = placement(W, H, seq, portrait);
      ctx.drawImage(frames[a]!, g.dx, g.dy, g.dw, g.dh);
      // Cross-fade into the next frame when both sides of the position are loaded.
      const f = pos - i0;
      const b = frames[i0 + 1];
      if (a === i0 && b && f > 0.01) {
        ctx.globalAlpha = f;
        ctx.drawImage(b, g.dx, g.dy, g.dw, g.dh);
        ctx.globalAlpha = 1;
      }
      const fade = (x0: number, y0: number, x1: number, y1: number, from: string, to: string) => {
        const gr = ctx.createLinearGradient(x0, y0, x1, y1);
        gr.addColorStop(0, from);
        gr.addColorStop(1, to);
        ctx.fillStyle = gr;
      };
      const clear = "rgba(5,7,13,0)";
      if (g.portrait) {
        fade(0, g.dy, 0, g.dy + g.dh * 0.2, GROUND, clear);
        ctx.fillRect(0, g.dy - 1, W, g.dh * 0.2 + 1);
        fade(0, g.dy + g.dh * 0.78, 0, g.dy + g.dh, clear, GROUND);
        ctx.fillRect(0, g.dy + g.dh * 0.78, W, g.dh * 0.22 + 1);
      } else {
        fade(g.dx, 0, g.dx + g.dw * 0.24, 0, GROUND, clear);
        ctx.fillRect(g.dx - 1, 0, g.dw * 0.24 + 1, H);
      }
      // The film dims under the last beat so the page below reads as the continuation, not a cut.
      const dim = smooth(0.8, 1, current) * 0.45;
      if (dim > 0) {
        ctx.fillStyle = `rgba(5,7,13,${dim})`;
        ctx.fillRect(0, 0, W, H);
      }
      drawHud(ctx, g, dets[Math.min(a, dets.length - 1)] ?? [], current, W, H, facts.photos);
      if (el.dataset.live !== "true") el.dataset.live = "true";
      drawn = pos;
    };

    const choreograph = (p: number) => {
      beats.forEach((b, i) => {
        const { opacity, y } = beatState(i, p);
        b.style.opacity = opacity.toFixed(3);
        b.style.transform = `translate3d(0, ${y.toFixed(1)}px, 0)`;
        b.style.visibility = opacity < 0.01 ? "hidden" : "visible";
        b.inert = opacity < 0.5;
      });
      const step = Math.min(BEATS, Math.floor(p * BEATS) + 1);
      if (counterEl) counterEl.textContent = `0${step}`;
      if (railEl) railEl.style.transform = `scaleX(${p.toFixed(4)})`;
      if (vrailEl) vrailEl.style.transform = `scaleY(${p.toFixed(4)})`;
      steps.forEach((s, i) => (s.dataset.state = i + 1 < step ? "done" : i + 1 === step ? "on" : "off"));
      const t = telemetry(p, facts);
      if (pillEl) {
        pillEl.dataset.on = t ? "true" : "false";
        if (t) {
          if (pillLabel) pillLabel.textContent = t.label;
          if (pillMain && pillMain.textContent !== t.main) pillMain.textContent = t.main;
          if (pillDelta) {
            pillDelta.textContent = t.delta ?? "";
            pillDelta.hidden = !t.delta;
          }
        }
      }
    };

    const tick = (now: number) => {
      const dt = last ? Math.min(64, now - last) / (1000 / 60) : 1;
      last = now;
      const k = scrubMode ? 1 : 1 - Math.pow(1 - EASE, dt);
      current += (target - current) * k;
      if (Math.abs(target - current) < 0.0004) current = target;
      film += (filmTarget - film) * k;
      if (Math.abs(filmTarget - film) < 0.01) film = filmTarget;
      paint(film);
      choreograph(current);
      raf = current !== target || film !== filmTarget ? requestAnimationFrame(tick) : 0;
      if (!raf) last = 0;
    };
    const wake = () => {
      if (!raf) raf = requestAnimationFrame(tick);
    };
    const onScroll = () => {
      target = progress();
      filmTarget = framePos(target);
      wake();
    };

    const resize = () => {
      const rect = el.getBoundingClientRect();
      W = rect.width;
      H = rect.height;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      el.width = Math.round(W * dpr);
      el.height = Math.round(H * dpr);
      paint(film);
    };

    const load = () => {
      loading = true;
      const gen = ++generation;
      frames = new Array(seq.count).fill(null);
      const queue = loadOrder(seq.count);
      const next = (): Promise<void> | undefined => {
        const i = queue.shift();
        if (i === undefined || !alive || gen !== generation) return;
        const img = new Image();
        img.decoding = "async";
        img.src = frameUrl(seq, i);
        return img
          .decode()
          .then(() => {
            if (!alive || gen !== generation) return;
            frames[i] = img;
            // Repaint when the new frame is nearer the playhead than the one on screen.
            if (drawn < 0 || Math.abs(i - film) < Math.abs(nearest(Math.floor(film)) - film) + 1) paint(film);
          })
          .catch(() => undefined)
          .then(next);
      };
      for (let c = 0; c < CONCURRENCY; c++) void next();
    };

    const onOrientation = () => {
      portrait = portraitQ.matches;
      seq = portrait ? manifest.mobile : manifest.desktop;
      dets = (portrait ? hud.mobile : hud.desktop) as Reticle[][];
      el.dataset.live = "false";
      drawn = -1;
      film = filmTarget = framePos(target);
      if (loading) load();
      resize();
    };

    if (scrubMode) {
      // Scrub mode: the slider is the playhead. Frames load on the first touch, so a visitor who
      // never scrubs downloads nothing beyond the poster.
      target = current = 0;
      scrubTo.current = (p: number) => {
        if (!loading) load();
        target = clamp01(p);
        filmTarget = framePos(target);
        wake();
      };
      choreograph(0);
      resize();
    } else {
      target = current = progress();
      film = filmTarget = framePos(target);
      choreograph(current);
      resize();
      load();
      window.addEventListener("scroll", onScroll, { passive: true });
    }
    window.addEventListener("resize", resize);
    portraitQ.addEventListener("change", onOrientation);
    return () => {
      alive = false;
      scrubTo.current = null;
      cancelAnimationFrame(raf);
      window.removeEventListener("scroll", onScroll);
      window.removeEventListener("resize", resize);
      portraitQ.removeEventListener("change", onOrientation);
      // Hand back to the CSS still: hide the canvas and put the opening beat back on top.
      el.dataset.live = "false";
      beats.forEach((b, i) => {
        b.style.opacity = "";
        b.style.transform = "";
        b.style.visibility = "";
        b.inert = i !== 0;
      });
      if (counterEl) counterEl.textContent = "01";
      if (railEl) railEl.style.transform = "";
      if (vrailEl) vrailEl.style.transform = "";
      if (pillEl) pillEl.dataset.on = "false";
      steps.forEach((s, i) => (s.dataset.state = i === 0 ? "on" : "off"));
      if (scrubEl) scrubEl.value = "0";
    };
  }, [scrubMode, facts]);

  const n = (v: number | null) => <span className="tabular">{v ?? "n/a"}</span>;
  const merged = facts.sightings - facts.unique;

  return (
    <section aria-label="Count it once" data-testid="hero" data-motion={optIn ? "on" : "auto"} className="cinema relative">
      <div ref={track} id="hero-film" data-hero-track className="cinema-track">
        <div data-hero-sticky className="cinema-sticky [container-type:size]">
          <picture className="cinema-poster">
            <source media={PORTRAIT} srcSet={frameUrl(manifest.mobile, 0)} width={manifest.mobile.width} height={manifest.mobile.height} />
            <img
              src={manifest.poster.src}
              width={manifest.poster.width}
              height={manifest.poster.height}
              alt=""
              fetchPriority="high"
              decoding="async"
              data-testid="hero-poster"
            />
          </picture>
          <canvas ref={canvas} aria-hidden data-testid="hero-canvas" className="cinema-canvas" />
          <div aria-hidden className="cinema-veil" />
          <div aria-hidden className="cinema-scrim" />

          {/* Optical frame: corner marks, as in a camera viewfinder. */}
          <div aria-hidden className="cinema-frame">
            <span data-c="tl" />
            <span data-c="tr" />
            <span data-c="bl" />
            <span data-c="br" />
          </div>

          {/* The real run's numbers, ticking with the scroll. */}
          <div ref={pill} className="cinema-telemetry" data-on="false" data-testid="hero-telemetry" aria-hidden>
            <span className="cinema-telemetry-dot" />
            <span className="cinema-telemetry-label">
              <span data-label>Detect</span> · Real run · FruitNeRF tree 1
            </span>
            <span className="cinema-telemetry-main tabular">
              <span data-main>
                {facts.photos} views · 0 raw sightings
              </span>
              <span data-delta className="cinema-telemetry-delta" hidden />
            </span>
          </div>

          {/* Vertical progress rail: where the visitor is in the four beats. */}
          <ol aria-hidden className="cinema-vrail">
            {STEPS.map((s, i) => (
              <li key={s} data-step data-state={i === 0 ? "on" : "off"}>
                <span className="tabular">0{i + 1}</span>
                <span>{s}</span>
              </li>
            ))}
            <span className="cinema-vrail-line">
              <span ref={vrail} />
            </span>
          </ol>

          <div ref={copy} className="cinema-copy">
            <div className="cinema-beats">
              <Beat n={0} eyebrow="Multi-view 3D deduplication · open research">
                <h1 className="cinema-display mt-5 text-ink">Count it once.</h1>
                <p className="mt-5 max-w-[33rem] text-[0.9375rem] leading-relaxed text-ink/80 sm:mt-6 sm:text-lg">
                  Walk around anything and take a few photos. CountOnce rebuilds the scene in 3D, works out which sightings
                  are the same object, and keeps the proof for every merge.
                </p>
                <div className="mt-7 flex flex-wrap items-center gap-2.5 sm:mt-8 sm:gap-3">
                  <Link href={workbenchHref} className="btn btn-primary btn-glow max-sm:h-10 max-sm:px-4 max-sm:text-[0.8125rem]">
                    Launch 3D workbench
                    <svg aria-hidden viewBox="0 0 16 16" className="size-3.5">
                      <path d="M3 8h9M8.5 4.5 12 8l-3.5 3.5" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
                    </svg>
                  </Link>
                  <Link href="/research" className="btn btn-secondary max-sm:h-10 max-sm:px-4 max-sm:text-[0.8125rem]">
                    Read the research
                  </Link>
                </div>
              </Beat>
              <Beat n={1} eyebrow="Detect">
                <h2 className="display-lg mt-5 text-ink">Every photo sees the same apple again.</h2>
                <p className="mt-5 max-w-[32rem] text-[0.9375rem] leading-relaxed text-ink/80 sm:text-lg">
                  {n(facts.photos)} photos of one real tree give {n(facts.sightings)} sightings. Neighbouring shots
                  overlap, so add them up and every repeat is counted twice.
                </p>
              </Beat>
              <Beat n={2} eyebrow="Merge">
                <h2 className="display-lg mt-5 text-ink">Rebuild the scene. Merge what lines up.</h2>
                <p className="mt-5 max-w-[32rem] text-[0.9375rem] leading-relaxed text-ink/80 sm:text-lg">
                  Sightlines from different photos that meet in 3D within a few pixels of reprojection error become one
                  object. On this tree {n(merged)} pairs merged, leaving {n(facts.unique)}. The rest are refused, with the
                  reason kept.
                </p>
              </Beat>
              <Beat n={3} eyebrow="Explore the real run">
                <h2 className="display-lg mt-5 text-ink">
                  {n(facts.unique)} counted.
                  {facts.hand !== null && (
                    <>
                      <br />
                      <span className="text-ink/55">{n(facts.hand)} by hand.</span>
                    </>
                  )}
                </h2>
                <p className="mt-5 max-w-[34rem] text-[0.9375rem] leading-relaxed text-ink/80 sm:text-lg">
                  A research prototype, under-counting this tree; adding up the per-photo counts gives {n(facts.sum)}. Below
                  is the actual reconstruction. Pick any apple to see the photos behind it.
                </p>
                <div className="mt-7 flex flex-wrap items-center gap-3">
                  <a href={stageHref} className="btn btn-primary">
                    Enter the 3D stage
                    <svg aria-hidden viewBox="0 0 16 16" className="size-3.5">
                      <path d="M8 3v9M4.5 8.5 8 12l3.5-3.5" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
                    </svg>
                  </a>
                  <Link href={workbenchHref} className="btn btn-secondary">
                    Open full workbench
                  </Link>
                </div>
              </Beat>
            </div>

            <div className="cinema-foot">
              <div className="flex min-w-0 flex-wrap items-center gap-x-4 gap-y-3">
                <button
                  type="button"
                  onClick={toggleMotion}
                  className="cinema-motion-toggle"
                  data-testid="hero-motion-toggle"
                  aria-controls="hero-film"
                >
                  {optIn ? (
                    <svg aria-hidden viewBox="0 0 12 12" className="size-3">
                      <rect x="2" y="2" width="2.75" height="8" rx="0.75" fill="currentColor" />
                      <rect x="7.25" y="2" width="2.75" height="8" rx="0.75" fill="currentColor" />
                    </svg>
                  ) : (
                    <svg aria-hidden viewBox="0 0 12 12" className="size-3">
                      <path d="M3 1.8v8.4a.6.6 0 0 0 .9.52l7-4.2a.6.6 0 0 0 0-1.04l-7-4.2A.6.6 0 0 0 3 1.8Z" fill="currentColor" />
                    </svg>
                  )}
                  {optIn ? "Stop scroll film" : "Play scroll film"}
                </button>
                <label className="cinema-scrub" data-testid="hero-scrub">
                  <span className="cinema-scrub-label">Scrub the film</span>
                  <input
                    ref={scrub}
                    type="range"
                    min={0}
                    max={1000}
                    step={1}
                    defaultValue={0}
                    aria-valuetext="Step 1 of 4"
                    onPointerDown={() => scrubTo.current?.(Number(scrub.current?.value ?? 0) / 1000)}
                    onInput={(e) => {
                      const v = Number(e.currentTarget.value) / 1000;
                      e.currentTarget.setAttribute("aria-valuetext", `Step ${Math.min(BEATS, Math.floor(v * BEATS) + 1)} of ${BEATS}: ${STEPS[Math.min(BEATS - 1, Math.floor(v * BEATS))]}`);
                      scrubTo.current?.(v);
                    }}
                  />
                </label>
                <div className="cinema-steps flex items-center gap-4" aria-hidden>
                  <span className="tabular text-xs text-ink">
                    <span ref={counter}>01</span>
                    <span className="text-ink-2"> / 0{BEATS}</span>
                  </span>
                  <span className="cinema-rail">
                    <span ref={rail} />
                  </span>
                </div>
              </div>
              <p className="max-w-[26rem] text-xs leading-relaxed text-ink-2 md:ml-auto md:text-right" data-testid="hero-caption">
                The opening film and its reticles are an atmospheric intro. Every 3D scene and benchmark below is real
                pipeline output.
              </p>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
