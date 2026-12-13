"use client";

/**
 * Drives the home hero. The markup is server-rendered; this component loads the 3D scene and runs
 * the single animation loop that reads scroll position and writes transforms, opacity and the
 * tally. Under `prefers-reduced-motion: reduce` it does nothing at all.
 */
import { useEffect, type RefObject } from "react";

import type { HeroData } from "@/lib/hero/data";
import { clamp01, ramp } from "@/lib/hero/math";

import type { HeroRenderer } from "./hero-scene";

/** Scroll progress at which each caption is fully shown: [fade in, fade out]. */
const BEATS: [number, number][] = [
  [-1, 0.16],
  [0.2, 0.42],
  [0.46, 0.76],
  [0.8, 2],
];
const FADE = 0.035;
/** Share of the gap closed per 60 Hz frame; smooths wheel steps without feeling behind. */
const EASE = 0.16;

export function HeroMotion({ data, root }: { data: HeroData; root: RefObject<HTMLElement | null> }) {
  useEffect(() => {
    const host = root.current;
    if (!host) return;
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)");
    let teardown = () => {};

    const start = () => {
      const track = host.querySelector<HTMLElement>("[data-hero-track]")!;
      const sticky = host.querySelector<HTMLElement>("[data-hero-sticky]")!;
      const canvas = host.querySelector<HTMLCanvasElement>("[data-hero-canvas]")!;
      const still = host.querySelector<HTMLElement>("[data-hero-still]")!;
      const deck = host.querySelector<HTMLElement>("[data-hero-deck]")!;
      const beats = [...host.querySelectorAll<HTMLElement>("[data-beat]")];
      const bar = host.querySelector<HTMLElement>("[data-hero-bar]")!;
      const hint = host.querySelector<HTMLElement>("[data-hero-hint]");
      const tally = host.querySelector<HTMLElement>("[data-hero-tally]")!;
      const unit = host.querySelector<HTMLElement>("[data-hero-unit]")!;

      let renderer: HeroRenderer | null = null;
      let loading = false;
      let cancelled = false;
      let raf = 0;
      let visible = true;
      let top = 0;
      let span = 1;
      let target = 0;
      let p = -1;
      let last = 0;
      let drag = 0;
      let dirty = true;
      let dragFrom: number | null = null;

      const measure = () => {
        const rect = track.getBoundingClientRect();
        top = rect.top + window.scrollY - (parseFloat(getComputedStyle(sticky).top) || 0);
        span = Math.max(1, rect.height - sticky.offsetHeight);
        dirty = true;
      };

      const paint = (value: number) => {
        beats.forEach((el, i) => {
          const [a, b] = BEATS[i]!;
          const o = Math.min(ramp(value, a - FADE, a), 1 - ramp(value, b, b + FADE));
          el.style.opacity = String(o);
          el.style.transform = `translate3d(0,${(1 - o) * (value < a ? 12 : -12)}px,0)`;
          el.style.visibility = o < 0.01 ? "hidden" : "visible";
          el.setAttribute("aria-hidden", String(o < 0.5));
        });
        bar.style.transform = `scaleX(${clamp01(value)})`;
        if (hint) hint.style.opacity = String(1 - ramp(value, 0.01, 0.07));
        const merge = ramp(value, 0.62, 0.76);
        const text = String(Math.round(data.sightings - (data.sightings - data.unique) * merge));
        if (tally.textContent !== text) tally.textContent = text;
        const word = merge > 0.98 ? "objects, each counted once" : merge > 0.02 ? "merging…" : "sightings in the photos";
        if (unit.textContent !== word) unit.textContent = word;
        canvas.dataset.progress = value.toFixed(3);
        canvas.style.cursor = value > 0.92 ? "ew-resize" : "auto";
      };

      const frame = (now: number) => {
        raf = 0;
        if (!visible) return;
        target = clamp01((window.scrollY - top) / span);
        const k = 1 - (1 - EASE) ** Math.min(4, (now - (last || now)) / 16.7 || 1);
        last = now;
        const next = p < 0 || Math.abs(target - p) < 0.0004 ? target : p + (target - p) * k;
        if (next !== p || dirty) {
          p = next;
          dirty = false;
          if (p < 0.9) drag *= 0.9;
          paint(p);
          renderer?.render(p, drag);
          if (drag && p < 0.9) dirty = Math.abs(drag) > 0.001;
        }
        raf = requestAnimationFrame(frame);
      };
      const wake = () => {
        if (!raf && visible) {
          last = 0;
          raf = requestAnimationFrame(frame);
        }
      };

      const load = () => {
        if (loading) return;
        loading = true;
        void import("./hero-scene")
          .then(({ createHeroRenderer }) => {
            if (cancelled) return;
            renderer = createHeroRenderer(canvas, data, () => {
              dirty = true;
            });
            dirty = true;
            canvas.style.opacity = "1";
            deck.style.opacity = "0";
          })
          .catch(() => {
            // No WebGL: show the drawn frame instead.
            deck.style.opacity = "0";
            still.style.opacity = "1";
          });
      };

      // Three.js waits for the first sign of use; desktops also fetch it once the page is idle. Until
      // then the stage shows the photos the sequence opens with.
      const intents = ["scroll", "pointerdown", "pointermove", "keydown", "touchstart", "wheel"] as const;
      const onIntent = () => load();
      for (const e of intents) window.addEventListener(e, onIntent, { once: true, passive: true });
      let timer = 0;
      const idle = () => {
        if (!window.matchMedia("(pointer: coarse), (max-width: 767px)").matches) timer = window.setTimeout(load, 900);
      };
      if (document.readyState === "complete") idle();
      else window.addEventListener("load", idle, { once: true });
      if (window.scrollY > 0) load();

      const io = new IntersectionObserver(([entry]) => {
        visible = entry?.isIntersecting ?? true;
        dirty = true;
        wake();
      });
      io.observe(track);
      const ro = new ResizeObserver(() => {
        measure();
        renderer?.resize();
      });
      ro.observe(canvas);
      ro.observe(document.body);

      const down = (e: PointerEvent) => {
        if (p > 0.92 && e.pointerType === "mouse") {
          dragFrom = e.clientX;
          canvas.setPointerCapture(e.pointerId);
        }
      };
      const move = (e: PointerEvent) => {
        if (dragFrom === null) return;
        drag += (dragFrom - e.clientX) * 0.006;
        dragFrom = e.clientX;
        dirty = true;
      };
      const up = () => {
        dragFrom = null;
      };
      canvas.addEventListener("pointerdown", down);
      canvas.addEventListener("pointermove", move);
      canvas.addEventListener("pointerup", up);

      measure();
      wake();

      return () => {
        cancelled = true;
        cancelAnimationFrame(raf);
        window.clearTimeout(timer);
        for (const e of intents) window.removeEventListener(e, onIntent);
        window.removeEventListener("load", idle);
        io.disconnect();
        ro.disconnect();
        canvas.removeEventListener("pointerdown", down);
        canvas.removeEventListener("pointermove", move);
        canvas.removeEventListener("pointerup", up);
        renderer?.dispose();
        canvas.style.opacity = "";
        still.style.opacity = "";
        deck.style.opacity = "";
        for (const el of beats) {
          el.removeAttribute("style");
          el.removeAttribute("aria-hidden");
        }
        tally.textContent = String(data.unique);
        unit.textContent = "objects, each counted once";
      };
    };

    const sync = () => {
      teardown();
      teardown = reduce.matches ? () => {} : start();
    };
    sync();
    reduce.addEventListener("change", sync);
    return () => {
      reduce.removeEventListener("change", sync);
      teardown();
    };
  }, [data, root]);

  return null;
}
