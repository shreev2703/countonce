"use client";

/**
 * The landing film, scrubbed by scroll. A 440vh runway holds a sticky full-bleed <canvas> that
 * draws a pre-extracted WebP sequence (scripts/extract-hero-frames.sh). The poster paints first as
 * a plain <img>; frames then stream in by stride (8, 4, 2, 1) so scrubbing is live within a second
 * and sharpens as the rest arrive. Position eases toward the scroll target with a frame-rate
 * independent lerp, and the two frames either side of it are cross-faded, so notched wheels feel
 * as smooth as trackpads. Four short beats sit in the film's negative space, one visible at a time.
 *
 * The film is an atmospheric intro, not pipeline output; the corner caption says so.
 *
 * Reduced motion gets one composed still. A small "Play hero motion" pill (shown by CSS only under
 * reduced motion, so it never shifts layout) lets those visitors opt into the scrubbed film for
 * this tab; the choice is kept in sessionStorage, never across sessions.
 */
import Link from "next/link";
import { useEffect, useRef, useSyncExternalStore, type ReactNode } from "react";

import manifest from "../../../public/hero/hero-manifest.json";

interface Sequence {
  pattern: string;
  count: number;
  width: number;
  height: number;
}

export interface CinemaFacts {
  photos: number;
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
/** sessionStorage key for a reduced-motion visitor who chose to play the film. */
export const MOTION_KEY = "countonce:hero-motion";
const MOTION_EVENT = "countonce:hero-motion";

function readOptIn(): boolean {
  try {
    return sessionStorage.getItem(MOTION_KEY) === "on";
  } catch {
    return false; // Storage can be blocked; the still is the safe default.
  }
}
function writeOptIn(on: boolean) {
  try {
    if (on) sessionStorage.setItem(MOTION_KEY, "on");
    else sessionStorage.removeItem(MOTION_KEY);
  } catch {
    // Ignore: without storage the choice cannot be kept, and the still stays.
  }
  window.dispatchEvent(new Event(MOTION_EVENT));
}
function subscribeOptIn(onChange: () => void) {
  window.addEventListener(MOTION_EVENT, onChange);
  return () => window.removeEventListener(MOTION_EVENT, onChange);
}

const clamp01 = (x: number) => Math.min(1, Math.max(0, x));
const smooth = (a: number, b: number, x: number) => {
  const t = clamp01((x - a) / (b - a));
  return t * t * (3 - 2 * t);
};
const frameUrl = (seq: Sequence, i: number) => seq.pattern.replace("{i}", String(i).padStart(4, "0"));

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

function Beat({ n, eyebrow, children }: { n: number; eyebrow: string; children: ReactNode }) {
  return (
    <div data-beat={n} className="cinema-beat" inert={n !== 0}>
      <p className="eyebrow">{eyebrow}</p>
      {children}
    </div>
  );
}

export function CinemaHero({ facts, demoHref, inspectHref }: { facts: CinemaFacts; demoHref: string; inspectHref: string }) {
  const track = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const copy = useRef<HTMLDivElement>(null);
  const rail = useRef<HTMLSpanElement>(null);
  const counter = useRef<HTMLSpanElement>(null);
  const optIn = useSyncExternalStore(subscribeOptIn, readOptIn, () => false);

  const toggleMotion = () => {
    // Turning the film off collapses the runway; keep the visitor on the hero rather than mid-page.
    if (optIn && track.current && track.current.getBoundingClientRect().top < 0) window.scrollTo({ top: 0 });
    writeOptIn(!optIn);
  };

  useEffect(() => {
    const el = canvas.current;
    const root = track.current;
    if (!el || !root || (window.matchMedia(REDUCED).matches && !optIn)) return;
    const ctx = el.getContext("2d", { alpha: false });
    if (!ctx) return;
    const counterEl = counter.current;
    const railEl = rail.current;

    const portraitQ = window.matchMedia(PORTRAIT);
    let portrait = portraitQ.matches;
    let seq: Sequence = portrait ? manifest.mobile : manifest.desktop;
    let frames: (HTMLImageElement | null)[] = [];
    let generation = 0;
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
      if (counter.current) counter.current.textContent = `0${step}`;
      if (rail.current) rail.current.style.transform = `scaleX(${p.toFixed(4)})`;
    };

    const tick = (now: number) => {
      const dt = last ? Math.min(64, now - last) / (1000 / 60) : 1;
      last = now;
      const k = 1 - Math.pow(1 - EASE, dt);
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
      el.dataset.live = "false";
      drawn = -1;
      film = filmTarget = framePos(target);
      load();
      resize();
    };

    target = current = progress();
    film = filmTarget = framePos(target);
    choreograph(current);
    resize();
    load();
    window.addEventListener("scroll", onScroll, { passive: true });
    window.addEventListener("resize", resize);
    portraitQ.addEventListener("change", onOrientation);
    return () => {
      alive = false;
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
    };
  }, [optIn]);

  const n = (v: number | null) => <span className="tabular">{v ?? "n/a"}</span>;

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

          <div ref={copy} className="cinema-copy">
            <div className="cinema-beats">
              <Beat n={0} eyebrow="Multi-view counting · research preview">
                <h1 className="display-xl mt-4 text-ink">Count it once.</h1>
                <p className="mt-4 max-w-[34rem] text-[0.9375rem] leading-relaxed text-ink/80 sm:mt-5 sm:text-lg">
                  Walk around anything and take a few photos. CountOnce works out which sightings are the same object, so
                  each one is counted once, and keeps the proof for every merge.
                </p>
                <div className="mt-6 flex items-center gap-2.5 sm:mt-7 sm:gap-3">
                  <Link href={demoHref} className="btn btn-primary max-sm:h-10 max-sm:px-4 max-sm:text-[0.8125rem]">
                    Explore the interactive demo
                  </Link>
                  <Link href="/research" className="btn btn-secondary max-sm:h-10 max-sm:px-4 max-sm:text-[0.8125rem]">
                    <span className="sm:hidden">Research</span>
                    <span className="max-sm:hidden">Read the research</span>
                  </Link>
                </div>
              </Beat>
              <Beat n={1} eyebrow="The problem">
                <h2 className="display-lg mt-4 text-ink">Every photo sees the same apple again.</h2>
                <p className="mt-5 max-w-[32rem] text-[0.9375rem] leading-relaxed text-ink/80 sm:text-lg">
                  Neighbouring shots overlap. Add up the per-photo counts and every repeat is counted twice. Trust the
                  single best photo and everything it missed is lost.
                </p>
              </Beat>
              <Beat n={2} eyebrow="The method">
                <h2 className="display-lg mt-4 text-ink">Rebuild the scene. Merge what lines up.</h2>
                <p className="mt-5 max-w-[32rem] text-[0.9375rem] leading-relaxed text-ink/80 sm:text-lg">
                  Every photo is placed in one shared 3D scene. Sightings whose sightlines meet within a few pixels of
                  reprojection error become one object. The rest are refused, and the reason is kept.
                </p>
              </Beat>
              <Beat n={3} eyebrow="The honest number">
                <h2 className="display-lg mt-4 text-ink">
                  {n(facts.unique)} counted.
                  {facts.hand !== null && (
                    <>
                      <br />
                      {n(facts.hand)} by hand.
                    </>
                  )}
                </h2>
                <p className="mt-5 max-w-[34rem] text-[0.9375rem] leading-relaxed text-ink/80 sm:text-lg">
                  One real FruitNeRF apple tree, {n(facts.photos)} photos. Simply adding up the per-photo counts gives{" "}
                  {n(facts.sum)}, closer this time. A research prototype, with every merge open to inspection.
                </p>
                <div className="mt-7 flex flex-wrap items-center gap-3">
                  <Link href={inspectHref} className="btn btn-primary">
                    Inspect this run
                  </Link>
                </div>
              </Beat>
            </div>

            <div className="cinema-foot">
              <div className="flex items-center gap-4">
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
                  {optIn ? "Show still image" : "Play hero motion"}
                </button>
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
                The opening film is an atmospheric intro. Every 3D view and number below comes from real pipeline runs.
              </p>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
