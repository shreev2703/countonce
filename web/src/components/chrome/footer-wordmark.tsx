"use client";

/**
 * The footer's full-width `CountOnce`, debossed into brushed stone, with a specular light that
 * follows the pointer inside the letterforms only.
 *
 * Layers (one SVG, so text, clip and light share a coordinate system at every width):
 *  1. the recessed floor: the glyphs filled with a slightly darker metal gradient;
 *  2. the light: a radial gradient (white core, ice-blue to cobalt halo, a faint warm rim) on a
 *     rect clipped to the same glyphs, so it can never spill onto the surface;
 *  3. the bevel: a filter that draws only an inner shadow on the glyphs' top-left walls, an inner
 *     highlight on their bottom-right walls and a thin light lip outside the lower edges.
 *
 * Motion: the pointer writes a target; one requestAnimationFrame loop eases the light toward it and
 * fades it in or out, writing SVG attributes through refs (no React state per move), and sleeps
 * once settled. Under `prefers-reduced-motion: reduce` nothing is tracked and the plain debossed
 * metal is all that renders.
 */
import { useEffect, useId, useRef } from "react";

const W = 1000;
const H = 176;
const EASE = 0.16;
const TEXT = {
  x: W / 2,
  y: 168,
  textAnchor: "middle" as const,
  textLength: 980,
  lengthAdjust: "spacing" as const,
  fontSize: 214,
  fontWeight: 520,
  letterSpacing: "-0.055em",
  style: { fontFamily: "var(--font-archivo), ui-sans-serif, sans-serif" },
};

export function FooterWordmark() {
  const uid = useId().replace(/[^a-zA-Z0-9_-]/g, "");
  const box = useRef<HTMLDivElement>(null);
  const svg = useRef<SVGSVGElement>(null);
  const spot = useRef<SVGRadialGradientElement>(null);
  const light = useRef<SVGGElement>(null);

  useEffect(() => {
    const el = box.current;
    const root = svg.current;
    const grad = spot.current;
    const layer = light.current;
    if (!el || !root || !grad || !layer) return;
    const reduced = window.matchMedia("(prefers-reduced-motion: reduce)");
    const s = { x: W / 2, y: H / 2, tx: W / 2, ty: H / 2, g: 0, tg: 0, raf: 0, fresh: true };

    const paint = () => {
      grad.setAttribute("cx", s.x.toFixed(1));
      grad.setAttribute("cy", s.y.toFixed(1));
      grad.setAttribute("fx", s.x.toFixed(1));
      grad.setAttribute("fy", s.y.toFixed(1));
      layer.style.opacity = s.g.toFixed(3);
    };
    const tick = () => {
      s.raf = 0;
      s.x += (s.tx - s.x) * EASE;
      s.y += (s.ty - s.y) * EASE;
      s.g += (s.tg - s.g) * EASE;
      paint();
      if (Math.abs(s.tx - s.x) > 0.3 || Math.abs(s.ty - s.y) > 0.3 || Math.abs(s.tg - s.g) > 0.004) {
        s.raf = requestAnimationFrame(tick);
      } else {
        s.x = s.tx;
        s.y = s.ty;
        s.g = s.tg;
        paint();
      }
    };
    const wake = () => {
      if (!s.raf) s.raf = requestAnimationFrame(tick);
    };
    const onMove = (e: PointerEvent) => {
      const r = root.getBoundingClientRect();
      if (r.width === 0) return;
      s.tx = ((e.clientX - r.left) / r.width) * W;
      s.ty = ((e.clientY - r.top) / r.height) * H;
      if (s.fresh) {
        // Enter where the pointer is instead of sweeping in from the last position.
        s.x = s.tx;
        s.y = s.ty;
        s.fresh = false;
      }
      s.tg = 1;
      wake();
    };
    const onLeave = () => {
      s.tg = 0;
      s.fresh = true;
      wake();
    };

    let attached = false;
    const sync = () => {
      if (reduced.matches && attached) {
        el.removeEventListener("pointermove", onMove);
        el.removeEventListener("pointerleave", onLeave);
        attached = false;
        cancelAnimationFrame(s.raf);
        s.raf = 0;
        s.g = s.tg = 0;
        paint();
      } else if (!reduced.matches && !attached) {
        el.addEventListener("pointermove", onMove, { passive: true });
        el.addEventListener("pointerleave", onLeave, { passive: true });
        attached = true;
      }
    };
    sync();
    reduced.addEventListener("change", sync);
    return () => {
      reduced.removeEventListener("change", sync);
      el.removeEventListener("pointermove", onMove);
      el.removeEventListener("pointerleave", onLeave);
      cancelAnimationFrame(s.raf);
    };
  }, []);

  const id = (name: string) => `fw-${name}-${uid}`;
  return (
    <div ref={box} aria-hidden className="site-footer-mark" data-testid="footer-wordmark">
      <svg ref={svg} viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="xMidYMax meet" focusable="false">
        <defs>
          <linearGradient id={id("floor")} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0" stopColor="#c3c8cf" />
            <stop offset="0.55" stopColor="#ccd1d7" />
            <stop offset="1" stopColor="#d6dadf" />
          </linearGradient>
          <radialGradient ref={spot} id={id("spot")} gradientUnits="userSpaceOnUse" cx={W / 2} cy={H / 2} r="190">
            <stop offset="0" stopColor="#ffffff" />
            <stop offset="0.1" stopColor="#f5f9ff" />
            <stop offset="0.26" stopColor="#bfdbfe" stopOpacity="0.95" />
            <stop offset="0.46" stopColor="#60a5fa" stopOpacity="0.72" />
            <stop offset="0.7" stopColor="#2563eb" stopOpacity="0.34" />
            <stop offset="0.86" stopColor="#f59e0b" stopOpacity="0.08" />
            <stop offset="1" stopColor="#2563eb" stopOpacity="0" />
          </radialGradient>
          <clipPath id={id("glyphs")}>
            <text {...TEXT}>CountOnce</text>
          </clipPath>
          <filter id={id("bevel")} x="-2%" y="-10%" width="104%" height="125%" colorInterpolationFilters="sRGB">
            <feComponentTransfer in="SourceAlpha" result="outside">
              <feFuncA type="table" tableValues="1 0" />
            </feComponentTransfer>
            {/* Top-left inner walls fall into shadow. */}
            <feGaussianBlur in="outside" stdDeviation="2.4" result="outsideBlur" />
            <feOffset in="outsideBlur" dx="2.6" dy="3.2" result="shadowShift" />
            <feFlood floodColor="#1a1f27" floodOpacity="0.5" />
            <feComposite in2="shadowShift" operator="in" />
            <feComposite in2="SourceAlpha" operator="in" result="innerShadow" />
            {/* Bottom-right inner walls catch the light. */}
            <feGaussianBlur in="outside" stdDeviation="0.8" result="outsideSharp" />
            <feOffset in="outsideSharp" dx="-1.4" dy="-1.6" result="lightShift" />
            <feFlood floodColor="#ffffff" floodOpacity="0.85" />
            <feComposite in2="lightShift" operator="in" />
            <feComposite in2="SourceAlpha" operator="in" result="innerLight" />
            {/* A hairline lip just outside the lower edges, where the stone meets the cut. */}
            <feOffset in="SourceAlpha" dx="0.6" dy="1.4" result="lipShift" />
            <feFlood floodColor="#ffffff" floodOpacity="0.75" />
            <feComposite in2="lipShift" operator="in" />
            <feComposite in2="SourceAlpha" operator="out" result="lip" />
            <feMerge>
              <feMergeNode in="lip" />
              <feMergeNode in="innerShadow" />
              <feMergeNode in="innerLight" />
            </feMerge>
          </filter>
        </defs>
        <text {...TEXT} fill={`url(#${id("floor")})`}>
          CountOnce
        </text>
        <g ref={light} clipPath={`url(#${id("glyphs")})`} className="site-footer-light" style={{ opacity: 0 }}>
          <rect width={W} height={H} fill={`url(#${id("spot")})`} />
        </g>
        <text {...TEXT} fill="#000" filter={`url(#${id("bevel")})`}>
          CountOnce
        </text>
      </svg>
    </div>
  );
}
