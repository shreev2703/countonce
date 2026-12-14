"use client";

/**
 * The landing film, scrubbed by scroll, with detection reticles laid over it in four beats:
 * 01 Capture, 02 Detect, 03 Merge, 04 Explore.
 *
 * Engine (one requestAnimationFrame loop, no React state per scroll pixel):
 *  - Scroll only writes `target` (0..1 of the runway). The loop eases `current` toward it with
 *    exponential damping and goes to sleep once they meet, so an idle page costs nothing.
 *  - Nothing but the poster is fetched up front, so frames never compete with first paint. Phones
 *    (< 640 px) wait for the first scroll or touch and then load a light 60-frame set (AVIF, WebP
 *    fallback); larger screens start once the page has loaded and gone idle. The reticle track
 *    (hud.json) is fetched with the frames, not bundled. Frames come as compressed blobs, every
 *    4th frame first so scrubbing answers at once, then the rest in parallel batches. Blobs are
 *    decoded off the main thread with createImageBitmap (img.decode() as the fallback) in a small
 *    window around the playhead, biased in the direction of travel; bitmaps that fall out of the
 *    window are closed, so memory stays bounded instead of holding every decoded frame.
 *  - The canvas is redrawn only when the resolved frame changes, at a device pixel ratio capped at
 *    1.5 and a backing width capped at 1600 px.
 *  - Reticles, the counter and the beat copy are plain DOM nodes written through refs, and only
 *    `transform` and `opacity` change per frame. React state changes on the four beat boundaries.
 *
 * The film is an AI-rendered studio illustration of the multi-view idea and its reticles are drawn
 * from colour-segmented apples in that render (scripts/extract-hero-hud.mjs); none of it is pipeline
 * output. So nothing on it names a run or carries a run's numbers: the readout is labelled "Concept
 * illustration" and narrates the idea in one plain line per beat. Real-run numbers start in the
 * sections below, which show real pipeline output; the footer says what the film is.
 *
 * Reduced motion means the poster only: one still screen whose step chips switch beats in place,
 * with no frames fetched. A "Play film" toggle (kept in localStorage) opts back into the
 * scroll-scrubbed film, whose copy then crossfades instead of sliding.
 *
 * As the film scrolls away, its copy and readout fade out before they reach the floating nav, so
 * hero text never runs under the nav links at any scroll position.
 */
import { useCallback, useEffect, useRef, useState, useSyncExternalStore } from "react";

import manifest from "../../../public/hero/hero-manifest.json";

interface SequenceSpec {
  pattern: string;
  count: number;
  width: number;
  height: number;
  stride?: number;
  formats?: string[];
}

export interface Sequence {
  pattern: string;
  count: number;
  width: number;
  height: number;
  /** Reticle-track frames per drawn frame: the light set keeps every 2nd mobile frame. */
  stride: number;
  /** Encodings on disk, best first; `{ext}` in the pattern takes the first one the browser decodes. */
  formats: readonly string[];
}

/** [track id, x, y, r]: apple centre and radius as shares of the frame (r of its width). */
type Reticle = [number, number, number, number];
type Hud = { desktop: Reticle[][]; mobile: Reticle[][] };

const seqOf = (s: SequenceSpec): Sequence => ({
  pattern: s.pattern,
  count: s.count,
  width: s.width,
  height: s.height,
  stride: s.stride ?? 1,
  formats: s.formats ?? ["webp"],
});
export const SEQUENCES = { desktop: seqOf(manifest.desktop), mobile: seqOf(manifest.mobile), lite: seqOf(manifest.mobileLite) };

const PORTRAIT = "(max-aspect-ratio: 1/1)";
/** Phones: the light frame set, fetched only after the first scroll or touch. */
export const PHONE = "(max-width: 639px)";
const REDUCED = "(prefers-reduced-motion: reduce)";
const HUD_URL = "/hero/hud.json";
/** A 2x2 AVIF (ffmpeg libaom-av1, still picture): decodes only where AVIF is supported. */
const AVIF_PROBE =
  "data:image/avif;base64,AAAAIGZ0eXBhdmlmAAAAAGF2aWZtaWYxbWlhZk1BMUIAAAD5bWV0YQAAAAAAAAAvaGRscgAAAAAAAAAAcGljdAAAAAAAAAAAAAAAAFBpY3R1cmVIYW5kbGVyAAAAAA5waXRtAAAAAAABAAAAHmlsb2MAAAAARAAAAQABAAAAAQAAASEAAAAUAAAAKGlpbmYAAAAAAAEAAAAaaW5mZQIAAAAAAQAAYXYwMUNvbG9yAAAAAGppcHJwAAAAS2lwY28AAAAUaXNwZQAAAAAAAAACAAAAAgAAABBwaXhpAAAAAAMICAgAAAAMYXYxQ4EADAAAAAATY29scm5jbHgAAgACAAIAAAAAF2lwbWEAAAAAAAAAAQABBAECgwQAAAAcbWRhdAoFGAA2wCAyCx/wAABYAAAAAK8w";
/** Hero text fades over at most this many pixels as it nears the nav, and is gone by the bar's edge. */
const EXIT_FADE_PX = 48;
const NAV_GAP_PX = 4;
const GROUND = manifest.ground;
/** The film plays over this share of the runway, then holds its last frame under the final beat. */
const FILM_SHARE = 0.94;
/** Exponential damping per 60 Hz frame, and the gap under which the loop goes to sleep. */
export const DAMPING = 0.14;
export const REST = 0.0004;
const BEATS = 4;
const SLOTS = 14;
const FETCHES = 6;
const DECODES = 3;
/** Decoded frames kept around the playhead: behind it, and ahead of it in the direction of travel. */
const KEEP_BEHIND = 6;
const KEEP_AHEAD = 12;
const MAX_DPR = 1.5;
const MAX_BACKING = 1600;
export const STEPS = ["Capture", "Detect", "Merge", "Explore"] as const;
/** localStorage key: "play" opts a reduced-motion visitor into the scroll-scrubbed film. */
export const MOTION_KEY = "countonce:hero-film";
const MOTION_EVENT = "countonce:hero-film";

function readPlay(): boolean {
  try {
    return localStorage.getItem(MOTION_KEY) === "play";
  } catch {
    return false;
  }
}
function writePlay(on: boolean) {
  try {
    if (on) localStorage.setItem(MOTION_KEY, "play");
    else localStorage.removeItem(MOTION_KEY);
  } catch {
    // Storage can be blocked; the choice then lasts for this page view only.
  }
  window.dispatchEvent(new Event(MOTION_EVENT));
}
function subscribePlay(onChange: () => void) {
  window.addEventListener(MOTION_EVENT, onChange);
  window.addEventListener("storage", onChange);
  return () => {
    window.removeEventListener(MOTION_EVENT, onChange);
    window.removeEventListener("storage", onChange);
  };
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
export const frameUrl = (seq: Sequence, i: number, ext = seq.formats[0] ?? "webp") =>
  seq.pattern.replace("{i}", String(i).padStart(4, "0")).replace("{ext}", ext);

/** The frame set for a screen: the light set on phones, the 10:9 crop in portrait, else 16:9. */
export function pickSequence(phone: boolean, portrait: boolean): { seq: Sequence; hud: keyof Hud } {
  if (phone) return { seq: SEQUENCES.lite, hud: "mobile" };
  return portrait ? { seq: SEQUENCES.mobile, hud: "mobile" } : { seq: SEQUENCES.desktop, hud: "desktop" };
}

let avifCheck: Promise<boolean> | null = null;
/** Whether this browser decodes AVIF, asked once per page. */
function supportsAvif(): Promise<boolean> {
  avifCheck ??= new Promise<boolean>((resolve) => {
    const img = new Image();
    img.onload = () => resolve(img.naturalWidth > 0);
    img.onerror = () => resolve(false);
    img.src = AVIF_PROBE;
  });
  return avifCheck;
}

let hudLoad: Promise<Hud | null> | null = null;
/** The reticle track, fetched with the frames instead of shipping ~80 KB of JSON in the bundle. */
function loadHud(): Promise<Hud | null> {
  hudLoad ??= fetch(HUD_URL)
    .then((r) => (r.ok ? (r.json() as Promise<Hud>) : null))
    .catch(() => null);
  return hudLoad;
}

/**
 * Opacity for hero text whose top edge is at `top` while the film scrolls away (`leaving`): 1 while
 * it is clear of the nav, fading to 0 by the time it reaches `bar` (the nav's bottom edge plus a
 * small gap). `rest` is where that top edge sits while the film is pinned, so the fade never starts
 * with a jump.
 */
export function exitOpacity(top: number, rest: number, bar: number, leaving: boolean): number {
  if (!leaving) return 1;
  const span = Math.max(1, Math.min(EXIT_FADE_PX, rest - bar));
  return clamp01((top - bar) / span);
}

/**
 * Fetch order: every 4th frame (plus the last, so the whole runway answers at once), then every
 * 2nd, then the rest, each pass skipping what is already queued.
 */
export function loadOrder(count: number): number[] {
  const seen = new Set<number>();
  const out: number[] = [];
  const add = (i: number) => {
    if (i >= 0 && i < count && !seen.has(i)) {
      seen.add(i);
      out.push(i);
    }
  };
  for (const stride of [4, 2, 1]) {
    for (let i = 0; i < count; i += stride) {
      add(i);
      if (i === 0 && stride === 4) add(count - 1);
    }
  }
  return out;
}

/** One damping step at frame-time `dt` (in 60 Hz frames); snaps to the target once it is close. */
export function damp(current: number, target: number, dt = 1): number {
  const next = current + (target - current) * (1 - Math.pow(1 - DAMPING, dt));
  return Math.abs(target - next) < REST ? target : next;
}

/** The beat (0..3) at runway progress `p`. */
export const beatOf = (p: number) => Math.min(BEATS - 1, Math.max(0, Math.floor(p * BEATS)));

/**
 * Opacity and lift of beat `i` at progress `p`: one beat at a time, with a short dark gap between.
 * With `still` (reduced motion) the copy only crossfades.
 */
export function beatState(i: number, p: number, still = false): { opacity: number; y: number } {
  const t = p * BEATS - i;
  const fadeIn = i === 0 ? 1 : smooth(0.02, 0.16, t);
  const fadeOut = i === BEATS - 1 ? 1 : 1 - smooth(0.84, 0.98, t);
  const opacity = Math.min(fadeIn, fadeOut);
  const y = still ? 0 : (1 - fadeIn) * 16 - (1 - fadeOut) * 16;
  return { opacity, y };
}

/**
 * The readout at progress `p`: one plain line per beat. The film is a concept illustration, so this
 * describes the idea only: no run, no photo or sighting counts, no frame numbers.
 */
export function telemetry(p: number): { label: string; main: string; delta: string | null } {
  if (p < 0.25) return { label: "01 Capture", main: "A ring of photos around one tree", delta: null };
  if (p < 0.5) return { label: "02 Detect", main: "Photos overlap · same apples seen again", delta: null };
  if (p < 0.75) return { label: "03 Merge", main: "Overlaps merged · counted once", delta: null };
  return { label: "04 Explore", main: "Each apple counted once", delta: null };
}

/** Reticle choreography at progress `p`. */
export function reticleState(p: number) {
  return {
    /** Whole layer: in through Detect, held through Merge, settled and dimmed under Explore. */
    show: smooth(0.25, 0.3, p) * (1 - 0.45 * smooth(0.8, 0.9, p)),
    /** Duplicate sightings slide into their twin. */
    merge: smooth(0.55, 0.68, p),
    /** The refused sighting is marked once the merge has run. */
    refuse: smooth(0.64, 0.7, p),
  };
}

/**
 * Where the frame is drawn inside a W x H box (CSS pixels); mirrors the .cinema-poster CSS.
 * Landscape cover-fits the film and slides it right so the copy owns the lower left; portrait
 * floats a width-led 10:9 crop in the upper half.
 */
function placement(W: number, H: number, seq: Sequence, portrait: boolean) {
  if (portrait) {
    const dw = Math.min(1.15 * W, 0.5 * H);
    const dh = (dw * seq.height) / seq.width;
    return { dx: (W - dw) / 2, dy: 0.33 * H - dh / 2, dw, dh, portrait };
  }
  const s = Math.max(W / seq.width, H / seq.height);
  const dw = seq.width * s;
  const dh = seq.height * s;
  return { dx: (W - dw) / 2 + 0.18 * W, dy: (H - dh) / 2, dw, dh, portrait };
}

interface Track {
  first: number;
  last: number;
  r: number;
}

function trackTable(frames: Reticle[][]): Map<number, Track> {
  const out = new Map<number, Track & { rs: number[] }>();
  frames.forEach((list, i) => {
    for (const [id, , , r] of list) {
      const t = out.get(id);
      if (t) {
        t.last = i;
        t.rs.push(r);
      } else out.set(id, { first: i, last: i, r, rs: [r] });
    }
  });
  for (const t of out.values()) t.r = t.rs.sort((a, b) => a - b)[t.rs.length >> 1]!;
  return out;
}

/** The steadiest track on screen through the merge: it plays the refused sighting. */
function outlierTrack(frames: Reticle[][], from: number, to: number): number {
  const seen = new Map<number, number>();
  for (let i = from; i <= to; i++) for (const [id] of frames[i] ?? []) seen.set(id, (seen.get(id) ?? 0) + 1);
  let best = -1;
  let n = -1;
  for (const [id, c] of seen) if (id % 2 === 0 && (c > n || (c === n && id < best))) [best, n] = [id, c];
  return best;
}

/** Corner brackets drawn twice: a dark outline under a bright stroke, so they hold on sunlit leaves. */
function Brackets({ className }: { className: string }) {
  const d = "M1 9V1h8M23 1h8v8M31 23v8h-8M9 31H1v-8";
  return (
    <svg viewBox="-1 -1 34 34" aria-hidden className={className} preserveAspectRatio="none">
      <path d={d} className="ret-halo" />
      <path d={d} className="ret-stroke" />
    </svg>
  );
}

function Slot() {
  return (
    <div className="ret" data-ret>
      <div className="ret-ghost" data-ghost>
        <Brackets className="ret-b ret-b-ghost" />
        <Brackets className="ret-b ret-b-refused" />
        <span className="ret-tag ret-tag-ghost" data-ghost-tag>
          seen again
        </span>
        <span className="ret-tag ret-tag-refused">✕ refused</span>
      </div>
      <div className="ret-fill" />
      <Brackets className="ret-b ret-b-main" />
      <Brackets className="ret-b ret-b-merged" />
      <span className="ret-tag ret-tag-main" data-main-tag>
        sighting
      </span>
      <span className="ret-tag ret-tag-merged">1 object</span>
    </div>
  );
}

export function CinemaHero({ stageHref }: { stageHref: string }) {
  const track = useRef<HTMLDivElement>(null);
  const sticky = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const layer = useRef<HTMLDivElement>(null);
  const copy = useRef<HTMLDivElement>(null);
  const readout = useRef<HTMLDivElement>(null);
  const jump = useRef<((p: number) => void) | null>(null);
  const [beat, setBeat] = useState(0);
  const reduced = useSyncExternalStore(subscribeReduced, () => window.matchMedia(REDUCED).matches, () => false);
  const play = useSyncExternalStore(subscribePlay, readPlay, () => false);
  // Reduced motion: the poster only, unless the visitor opted into the film.
  const still = reduced && !play;

  useEffect(() => {
    const el = canvas.current;
    const root = track.current;
    const hudLayer = layer.current;
    if (!el || !root || !hudLayer) return;
    const ctx = el.getContext("2d", { alpha: false });
    if (!ctx) return;

    const q = (node: HTMLElement, sel: string) => node.querySelector<HTMLElement>(sel)!;
    const slots = Array.from(hudLayer.querySelectorAll<HTMLElement>("[data-ret]")).map((node) => ({
      node,
      ghost: q(node, "[data-ghost]"),
      mainB: q(node, ".ret-b-main"),
      mergedB: q(node, ".ret-b-merged"),
      ghostB: q(node, ".ret-b-ghost"),
      refusedB: q(node, ".ret-b-refused"),
      mainTag: q(node, "[data-main-tag]"),
      mergedTag: q(node, ".ret-tag-merged"),
      ghostTag: q(node, "[data-ghost-tag]"),
      refusedTag: q(node, ".ret-tag-refused"),
      track: -1,
      size: 0,
      cache: new Map<string, string>(),
    }));
    const beats = Array.from(copy.current?.querySelectorAll<HTMLElement>("[data-beat]") ?? []);
    const rLabel = readout.current?.querySelector<HTMLElement>("[data-label]");
    const rMain = readout.current?.querySelector<HTMLElement>("[data-main]");
    const rDelta = readout.current?.querySelector<HTMLElement>("[data-delta]");
    const write = (node: HTMLElement, cache: Map<string, string>, key: string, prop: "transform" | "opacity" | "visibility", value: string) => {
      if (cache.get(key) === value) return;
      cache.set(key, value);
      node.style[prop] = value;
    };
    const rootCache = new Map<string, string>();
    const text = (node: HTMLElement | null | undefined, value: string) => {
      if (node && node.textContent !== value) node.textContent = value;
    };

    const portraitQ = window.matchMedia(PORTRAIT);
    const phoneQ = window.matchMedia(PHONE);
    let seq: Sequence = SEQUENCES.desktop;
    let hudKey: keyof Hud = "desktop";
    let hudData: Hud | null = null;
    let dets: Reticle[][] = [];
    let tracks = trackTable(dets);
    let outlier = -1;
    let armed = false;
    let ext = "webp";
    let blobs: (Blob | null)[] = [];
    let bitmaps: (ImageBitmap | HTMLImageElement | null)[] = [];
    let decoding = new Set<number>();
    let generation = 0;
    let alive = true;
    let W = 0;
    let H = 0;
    let target = 0;
    let current = 0;
    let raf = 0;
    let last = 0;
    let drawnIndex = -1;
    let drawnExact = false;
    let shownBeat = -1;
    let direction = 1;
    let geom = placement(1, 1, seq, portraitQ.matches);
    const canBitmap = typeof createImageBitmap === "function";

    const frameIndex = (p: number) => Math.round(clamp01(p / FILM_SHARE) * (seq.count - 1));
    /** The reticle-track frame under drawn frame `i`. */
    const hudIndex = (i: number) => Math.min(i * seq.stride, Math.max(0, dets.length - 1));
    const progress = () => {
      if (still) return current;
      const r = root.getBoundingClientRect();
      const run = root.offsetHeight - window.innerHeight;
      return run > 0 ? clamp01(-r.top / run) : 0;
    };
    const nearestDecoded = (i: number) => {
      for (let d = 0; d < bitmaps.length; d++) {
        if (bitmaps[i - d]) return i - d;
        if (bitmaps[i + d]) return i + d;
      }
      return -1;
    };

    const decode = (i: number, gen: number) => {
      const blob = blobs[i];
      if (!blob || bitmaps[i] || decoding.has(i)) return;
      decoding.add(i);
      const done = (img: ImageBitmap | HTMLImageElement | null) => {
        decoding.delete(i);
        if (!alive || gen !== generation) {
          if (img && "close" in img) img.close();
          return;
        }
        if (img) bitmaps[i] = img;
        schedule();
        // A frame nearer the playhead than the one on screen: draw it now.
        const want = frameIndex(current);
        if (!drawnExact && Math.abs(i - want) <= Math.abs(drawnIndex - want)) wake(true);
      };
      if (canBitmap) {
        createImageBitmap(blob)
          .then(done)
          .catch(() => done(null));
      } else {
        const img = new Image();
        const url = URL.createObjectURL(blob);
        img.src = url;
        img
          .decode()
          .then(() => done(img))
          .catch(() => done(null))
          .finally(() => URL.revokeObjectURL(url));
      }
    };

    /** Keep a window of decoded frames around the playhead; close the rest. */
    const schedule = () => {
      if (!alive) return;
      const at = frameIndex(current);
      const lo = at - (direction > 0 ? KEEP_BEHIND : KEEP_AHEAD);
      const hi = at + (direction > 0 ? KEEP_AHEAD : KEEP_BEHIND);
      for (let i = 0; i < bitmaps.length; i++) {
        const b = bitmaps[i];
        if (b && (i < lo - 2 || i > hi + 2) && i !== drawnIndex) {
          if ("close" in b) b.close();
          bitmaps[i] = null;
        }
      }
      // Nearest first, in the direction of travel first at equal distance.
      for (let d = 0; d <= Math.max(KEEP_AHEAD, KEEP_BEHIND) && decoding.size < DECODES; d++) {
        for (const i of direction > 0 ? [at + d, at - d] : [at - d, at + d]) {
          if (i >= lo && i <= hi && i >= 0 && i < seq.count && decoding.size < DECODES) decode(i, generation);
        }
      }
    };

    const fetchAll = () => {
      const gen = ++generation;
      for (const b of bitmaps) if (b && "close" in b) b.close();
      blobs = new Array(seq.count).fill(null);
      bitmaps = new Array(seq.count).fill(null);
      decoding = new Set();
      drawnIndex = -1;
      drawnExact = false;
      const queue = loadOrder(seq.count);
      const next = (): Promise<void> | undefined => {
        const i = queue.shift();
        if (i === undefined || !alive || gen !== generation) return;
        return fetch(frameUrl(seq, i, ext))
          .then((r) => (r.ok ? r.blob() : null))
          .then((b) => {
            if (!alive || gen !== generation || !b) return;
            blobs[i] = b;
            const at = frameIndex(current);
            if (Math.abs(i - at) <= KEEP_AHEAD || drawnIndex < 0) schedule();
          })
          .catch(() => undefined)
          .then(next);
      };
      for (let c = 0; c < FETCHES; c++) void next();
    };

    const resize = () => {
      const rect = el.getBoundingClientRect();
      W = rect.width;
      H = rect.height;
      const scale = Math.min(window.devicePixelRatio || 1, MAX_DPR, MAX_BACKING / Math.max(W, 1));
      el.width = Math.round(W * scale);
      el.height = Math.round(H * scale);
      ctx.setTransform(scale, 0, 0, scale, 0, 0);
      geom = placement(W, H, seq, portraitQ.matches);
      drawnIndex = -1;
      wake(true);
    };

    const draw = (at: number) => {
      const i = nearestDecoded(at);
      if (i < 0) return;
      const exact = i === at;
      if (i === drawnIndex && exact === drawnExact) return;
      const g = geom;
      ctx.globalAlpha = 1;
      ctx.fillStyle = GROUND;
      ctx.fillRect(0, 0, W, H);
      ctx.drawImage(bitmaps[i]!, g.dx, g.dy, g.dw, g.dh);
      drawnIndex = i;
      drawnExact = exact;
      if (el.dataset.live !== "true") el.dataset.live = "true";
    };

    /** Reticles, written straight to the DOM; only transform and opacity change per frame. */
    const reticles = (p: number, drawn: number) => {
      const at = hudIndex(drawn);
      const list = dets[at] ?? [];
      const st = reticleState(p);
      const present = new Set(list.map((d) => d[0]));
      for (const s of slots) if (s.track >= 0 && !present.has(s.track)) s.track = -1;
      const bound = new Map(slots.filter((s) => s.track >= 0).map((s) => [s.track, s]));
      const g = geom;
      // The copy owns the lower left (landscape) or the lower half (portrait).
      const blocked = (x: number, y: number) => (g.portrait ? y > H * 0.58 || y < 72 : (x < Math.min(W * 0.46, 640) && y > H * 0.42) || y < 120);
      let k = 0;
      for (const [id, x, y] of list) {
        let s = bound.get(id);
        if (!s) {
          s = slots.find((c) => c.track < 0);
          if (!s) continue;
          s.track = id;
          // Size and tags change only when a slot is bound to a new apple, never per frame.
          const t = tracks.get(id);
          const size = Math.round(Math.max(g.portrait ? 18 : 22, (t?.r ?? 0.01) * 2 * g.dw * 1.55));
          if (size !== s.size) {
            s.size = size;
            s.node.style.width = s.node.style.height = `${size}px`;
          }
        }
        const t = tracks.get(id)!;
        const life = (t.first > 0 ? smooth(t.first - 1, t.first + 3, at) : 1) * (t.last < dets.length - 1 ? 1 - smooth(t.last - 3, t.last + 1, at) : 1);
        const cx = g.dx + x * g.dw;
        const cy = g.dy + y * g.dh;
        const lock = smooth(0.26 + k * 0.009, 0.31 + k * 0.009, p);
        const zone = blocked(cx, cy) ? 0 : 1;
        k++;
        const a = st.show * lock * life * zone;
        const scale = 1 + (1 - lock) * 0.6;
        write(s.node, s.cache, "t", "transform", `translate3d(${(cx - s.size / 2).toFixed(1)}px,${(cy - s.size / 2).toFixed(1)}px,0) scale(${scale.toFixed(3)})`);
        write(s.node, s.cache, "o", "opacity", a.toFixed(3));
        write(s.node, s.cache, "v", "visibility", a < 0.005 ? "hidden" : "visible");
        const dup = id % 2 === 0;
        const refused = id === outlier;
        // Tags label the first few reticles only, and step back under the final beat.
        const tagged = k <= 6 ? 1 - smooth(0.78, 0.86, p) : 0;
        const op = (node: HTMLElement, key: string, v: number) => write(node, s.cache, key, "opacity", v.toFixed(3));
        if (dup) {
          // The second sighting of the same apple, from another photo, slides into the first; the
          // refused one stops short and is struck in coral.
          const ang = id * 2.39996;
          const reach = refused ? 0.45 * st.merge : st.merge;
          const off = (1 - reach) * s.size * 0.62;
          write(s.ghost, s.cache, "gt", "transform", `translate3d(${(Math.cos(ang) * off).toFixed(1)}px,${(Math.sin(ang) * off).toFixed(1)}px,0)`);
          op(s.ghost, "go", refused ? 1 : 1 - st.merge);
          const r = refused ? st.refuse : 0;
          op(s.ghostB, "gb", 1 - r);
          op(s.refusedB, "rb", r);
          op(s.ghostTag, "gtg", tagged * (1 - r));
          op(s.refusedTag, "rtg", r);
        } else op(s.ghost, "go", 0);
        const merged = dup && !refused ? smooth(0.6, 0.68, p) : 0;
        op(s.mainB, "mb", 1 - merged);
        op(s.mergedB, "eb", merged);
        op(s.mainTag, "mtg", tagged * (1 - merged));
        op(s.mergedTag, "etg", tagged * merged);
      }
      for (const s of slots) {
        if (s.track < 0) {
          write(s.node, s.cache, "o", "opacity", "0");
          write(s.node, s.cache, "v", "visibility", "hidden");
        }
      }
    };

    const choreograph = (p: number) => {
      beats.forEach((b, i) => {
        const { opacity, y } = beatState(i, p, reduced);
        const c = rootCache;
        write(b, c, `bo${i}`, "opacity", opacity.toFixed(3));
        write(b, c, `bt${i}`, "transform", `translate3d(0,${y.toFixed(1)}px,0)`);
        write(b, c, `bv${i}`, "visibility", opacity < 0.01 ? "hidden" : "visible");
        b.inert = opacity < 0.5;
      });
      const t = telemetry(p);
      text(rLabel, t.label);
      text(rMain, t.main);
      if (rDelta) {
        text(rDelta, t.delta ?? "");
        rDelta.hidden = !t.delta;
      }
      const b = beatOf(p);
      if (b !== shownBeat) {
        shownBeat = b;
        setBeat(b);
      }
    };

    const tick = (now: number) => {
      raf = 0;
      const dt = last ? Math.min(4, (now - last) / (1000 / 60)) : 1;
      last = now;
      const before = frameIndex(current);
      current = still ? target : damp(current, target, dt);
      const at = frameIndex(current);
      if (at !== before) {
        direction = at > before ? 1 : -1;
        schedule();
      }
      draw(at);
      reticles(current, at);
      choreograph(current);
      if (current !== target) raf = requestAnimationFrame(tick);
      else last = 0;
    };
    /** Start the loop if it sleeps. `force` repaints even when the playhead has not moved. */
    function wake(force = false) {
      if (force) drawnIndex = -1;
      if (!raf) raf = requestAnimationFrame(tick);
    }
    const onScroll = () => {
      target = progress();
      wake();
    };
    jump.current = (p: number) => {
      target = clamp01(p);
      wake();
    };

    /** Point the reticles at the track for the current frame set, once hud.json is in. */
    const applyHud = () => {
      dets = hudData ? hudData[hudKey] : [];
      tracks = trackTable(dets);
      outlier = dets.length ? outlierTrack(dets, hudIndex(frameIndex(0.55)), hudIndex(frameIndex(0.75))) : -1;
      for (const s of slots) s.track = -1;
    };

    const setup = () => {
      const pick = pickSequence(phoneQ.matches, portraitQ.matches);
      seq = pick.seq;
      hudKey = pick.hud;
      applyHud();
      el.dataset.live = "false";
      if (armed) void supportsAvif().then(start);
      resize();
    };
    /** Fetch the current set in the best encoding this browser decodes. */
    function start(avif: boolean) {
      if (!alive) return;
      ext = seq.formats.find((f) => f !== "avif" || avif) ?? "webp";
      fetchAll();
    }

    // Frames load only when they can be used, and never ahead of first paint.
    const triggers = ["scroll", "touchstart", "pointerdown", "wheel", "keydown"] as const;
    let idle = 0;
    let idleTimer = 0;
    const disarm = () => {
      for (const t of triggers) window.removeEventListener(t, arm);
      window.removeEventListener("load", whenIdle);
      if (idle && typeof window.cancelIdleCallback === "function") window.cancelIdleCallback(idle);
      clearTimeout(idleTimer);
    };
    function arm() {
      if (armed || !alive) return;
      armed = true;
      disarm();
      void loadHud().then((h) => {
        if (!alive || !h) return;
        hudData = h;
        applyHud();
        wake(true);
      });
      void supportsAvif().then(start);
    }
    function whenIdle() {
      if (typeof window.requestIdleCallback === "function") idle = window.requestIdleCallback(arm, { timeout: 2000 });
      else idleTimer = setTimeout(arm, 200) as unknown as number;
    }

    target = current = still ? 0 : progress();
    setup();
    if (!still) {
      window.addEventListener("scroll", onScroll, { passive: true });
      // Phones wait for the visitor to scroll or touch; larger screens start once the page is idle.
      // A page restored mid-scroll has already been scrolled, so it starts at once.
      for (const t of triggers) window.addEventListener(t, arm, { passive: true });
      if (window.scrollY > 0) arm();
      else if (!phoneQ.matches) {
        if (document.readyState === "complete") whenIdle();
        else window.addEventListener("load", whenIdle);
      }
    }
    window.addEventListener("resize", resize);
    portraitQ.addEventListener("change", setup);
    phoneQ.addEventListener("change", setup);
    return () => {
      alive = false;
      disarm();
      jump.current = null;
      cancelAnimationFrame(raf);
      for (const b of bitmaps) if (b && "close" in b) b.close();
      window.removeEventListener("scroll", onScroll);
      window.removeEventListener("resize", resize);
      portraitQ.removeEventListener("change", setup);
      phoneQ.removeEventListener("change", setup);
      el.dataset.live = "false";
    };
  }, [still, reduced]);

  /**
   * The film's exit: as the pinned screen scrolls away, its copy and readout fade out before their
   * top edge reaches the nav, so no hero text ever sits under the nav links.
   */
  useEffect(() => {
    const pin = sticky.current;
    const copyEl = copy.current;
    const readEl = readout.current;
    if (!pin || !copyEl || !readEl) return;
    let raf = 0;
    const cache = new Map<HTMLElement, string>();
    const set = (node: HTMLElement, o: number) => {
      const v = o >= 1 ? "" : o.toFixed(3);
      if (cache.get(node) === v) return;
      cache.set(node, v);
      node.style.opacity = v;
      node.style.visibility = o <= 0 ? "hidden" : "";
      node.inert = o < 0.5;
    };
    /** Top edge of the copy that is on screen: the visible beat, else the step chips. */
    const copyTop = () => {
      let top = Infinity;
      for (const b of copyEl.querySelectorAll<HTMLElement>("[data-beat]")) {
        if (b.style.visibility !== "hidden") top = Math.min(top, b.getBoundingClientRect().top);
      }
      const foot = copyEl.querySelector<HTMLElement>(".cinema-foot");
      return Number.isFinite(top) ? top : (foot?.getBoundingClientRect().top ?? 0);
    };
    const read = () => {
      raf = 0;
      const box = pin.getBoundingClientRect();
      if (box.bottom < 0 || box.top > window.innerHeight) return;
      const nav = document.querySelector<HTMLElement>(".site-nav");
      const bar = (nav?.offsetHeight ?? 52) + NAV_GAP_PX;
      // Pinned: top is 0. Leaving: the whole screen moves up by -top.
      const shift = Math.min(0, box.top);
      const leaving = shift < -0.5;
      const ct = copyTop();
      const rt = readEl.getBoundingClientRect().top;
      set(copyEl, exitOpacity(ct, ct - shift, bar, leaving));
      set(readEl, exitOpacity(rt, rt - shift, bar, leaving));
    };
    const onScroll = () => {
      if (!raf) raf = requestAnimationFrame(read);
    };
    read();
    window.addEventListener("scroll", onScroll, { passive: true });
    window.addEventListener("resize", onScroll);
    return () => {
      cancelAnimationFrame(raf);
      window.removeEventListener("scroll", onScroll);
      window.removeEventListener("resize", onScroll);
    };
  }, [still]);

  /** Chips: scroll to the middle of a beat (its end, for the last), or switch in place when still. */
  const goTo = useCallback(
    (i: number) => {
      const p = i === BEATS - 1 ? 1 : (i + 0.5) / BEATS;
      if (still) {
        jump.current?.(p);
        return;
      }
      const root = track.current;
      if (!root) return;
      const run = root.offsetHeight - window.innerHeight;
      const top = root.getBoundingClientRect().top + window.scrollY + run * p;
      window.scrollTo({ top, behavior: reduced ? "instant" : "smooth" });
    },
    [still, reduced],
  );


  return (
    <section
      aria-label="Count it once"
      data-testid="hero"
      data-film={still ? "static" : "scroll"}
      data-motion-optin={play ? "true" : undefined}
      data-nav-theme="dark"
      data-nav-opener
      className="cinema theme-film relative"
    >
      <div ref={track} id="hero-film" data-hero-track className="cinema-track">
        <div ref={sticky} data-hero-sticky className="cinema-sticky [container-type:size]">
          <picture className="cinema-poster">
            <source media={PORTRAIT} srcSet={manifest.posterMobile.src} width={manifest.posterMobile.width} height={manifest.posterMobile.height} />
            <img src={manifest.poster.src} width={manifest.poster.width} height={manifest.poster.height} alt="" fetchPriority="high" decoding="async" data-testid="hero-poster" />
          </picture>
          <canvas ref={canvas} aria-hidden data-testid="hero-canvas" className="cinema-canvas" />
          <div aria-hidden className="cinema-grain" />
          <div aria-hidden className="cinema-vignette" />
          <div ref={layer} aria-hidden className="cinema-reticles" data-testid="hero-reticles">
            {Array.from({ length: SLOTS }, (_, i) => (
              <Slot key={i} />
            ))}
          </div>

          {/* Labelled as what it is: the film is an illustration, so the readout narrates the idea. */}
          <div ref={readout} className="cinema-readout" data-testid="hero-telemetry" data-nav-text aria-hidden>
            <span className="cinema-readout-label">
              <span className="cinema-readout-src" data-testid="hero-film-label">
                Concept illustration
              </span>
              <span className="cinema-readout-sep" />
              <span data-label>01 Capture</span>
            </span>
            <span className="cinema-readout-main tabular">
              <span data-main>{telemetry(0).main}</span>
              <span data-delta className="cinema-readout-delta" hidden />
            </span>
          </div>

          <div ref={copy} className="cinema-copy">
            <div className="cinema-beats">
              <div data-beat={0} data-nav-text className="cinema-beat">
                <p className="cinema-eyebrow">
                  <span className="tabular">01</span> Capture
                </p>
                <h1 className="cinema-display">Count it once.</h1>
                <p className="cinema-lede">
                  Walk around anything and take a few photos. CountOnce rebuilds the scene in 3D, works out which sightings are the
                  same object, and keeps the proof for every merge.
                </p>
              </div>
              <div data-beat={1} data-nav-text className="cinema-beat" inert>
                <p className="cinema-eyebrow">
                  <span className="tabular">02</span> Detect
                </p>
                <h2 className="cinema-title">Every photo sees the same apple again.</h2>
                <p className="cinema-lede">
                  Neighbouring shots overlap, so the same apple turns up in several photos. Add up the per-photo counts and every
                  repeat is counted twice.
                </p>
              </div>
              <div data-beat={2} data-nav-text className="cinema-beat" inert>
                <p className="cinema-eyebrow">
                  <span className="tabular">03</span> Merge
                </p>
                <h2 className="cinema-title">Rebuild the scene. Merge what lines up.</h2>
                <p className="cinema-lede">
                  Sightlines from different photos that meet in 3D within a few pixels become one object. A match that misses is
                  refused, with the reason kept.
                </p>
              </div>
              <div data-beat={3} data-nav-text className="cinema-beat" inert>
                <p className="cinema-eyebrow">
                  <span className="tabular">04</span> Explore
                </p>
                <h2 className="cinema-title">Each object, counted once.</h2>
                <p className="cinema-lede">
                  That is the idea. Further down is what the pipeline itself produces: the 3D proof behind every merge, and where
                  this research prototype still under-counts.
                </p>
                <a href={stageHref} className="cinema-cta" data-testid="hero-cta">
                  Try the 3D demo
                  <svg aria-hidden viewBox="0 0 16 16" className="size-3.5">
                    <path d="M8 3v9M4.5 8.5 8 12l3.5-3.5" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
                  </svg>
                </a>
              </div>
            </div>

            <div className="cinema-foot" data-nav-text>
              <nav aria-label="Film steps" className="cinema-chips" data-testid="hero-chips">
                {STEPS.map((s, i) => (
                  <button
                    key={s}
                    type="button"
                    className="cinema-chip"
                    data-active={beat === i ? "true" : "false"}
                    aria-current={beat === i ? "step" : undefined}
                    aria-label={`${s}, step ${i + 1} of ${STEPS.length}`}
                    onClick={() => goTo(i)}
                  >
                    <span className="tabular">0{i + 1}</span>
                    <span className="cinema-chip-label">{s}</span>
                  </button>
                ))}
              </nav>
              {reduced && (
                <button
                  type="button"
                  onClick={() => writePlay(still)}
                  className="cinema-pause"
                  data-testid="hero-motion-toggle"
                  aria-pressed={still}
                  aria-controls="hero-film"
                >
                  {still ? "Play film" : "Pause film"}
                </button>
              )}
            </div>
          </div>
        </div>
      </div>
      <div aria-hidden className="cinema-handoff" />
    </section>
  );
}
