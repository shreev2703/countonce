"use client";

import { m, useMotionValue, useMotionValueEvent, useScroll, useTransform, type MotionValue } from "framer-motion";
import Link from "next/link";
import { useEffect, useRef, useState } from "react";

import { useMedia } from "@/lib/use-media";

/*
 * Illustration of the idea (not a measured result). Nine apples hang on one branch. Five overlapping
 * photos each see four of them, so adding up the photos says 20. Scrolling lifts every sighting into
 * one shared scene, where sightings of the same apple land on top of each other: 9 apples.
 */
const APPLES: [number, number][] = [
  [40, 92],
  [112, 40],
  [172, 118],
  [240, 66],
  [300, 140],
  [362, 58],
  [424, 116],
  [492, 46],
  [560, 104],
];
const WINDOW = 240;
const STEP = 90;
const CARD_W = 176;
const CARD_H = 128;
const S = (CARD_W - 16) / WINDOW;
type Card = { i: number; x: number; y: number; w0: number };
type Sight = { key: string; card: number; obj: number; from: readonly [number, number] };
interface Layout {
  cards: Card[];
  scene: { x: number; y: number; w: number; h: number };
  sightings: Sight[];
  viewBox: string;
  /** Reduced motion shows only the merged scene, so the empty photo area is cropped away. */
  stillViewBox: string;
}

/** Wide: five photos in a row above the scene. Narrow (phones): 3 + 2 photos, scene below. */
function layout(narrow: boolean): Layout {
  const cards = [0, 1, 2, 3, 4].map((i) =>
    narrow
      ? { i, x: i < 3 ? 12 + i * 200 : 112 + (i - 3) * 200, y: i < 3 ? 10 : 190, w0: i * STEP }
      : { i, x: 20 + i * 196, y: i % 2 ? 46 : 26, w0: i * STEP },
  );
  const scene = narrow ? { x: 6, y: 300, w: 600, h: 190 } : { x: 200, y: 150, w: 600, h: 190 };
  const sightings = cards.flatMap((c) =>
    APPLES.flatMap(([wx, wy], obj) =>
      wx >= c.w0 && wx <= c.w0 + WINDOW
        ? [{ key: `${c.i}-${obj}`, card: c.i, obj, from: [c.x + 8 + (wx - c.w0) * S, c.y + 10 + wy * S] as const }]
        : [],
    ),
  );
  return { cards, scene, sightings, viewBox: narrow ? "0 0 612 520" : "0 0 1000 380", stillViewBox: narrow ? "0 270 612 250" : "0 110 1000 270" };
}

const WIDE = layout(false);
const NARROW = layout(true);
const SIGHTINGS = WIDE.sightings;
const TOTAL = SIGHTINGS.length;
const UNIQUE = APPLES.length;

const RED = "#e5484d";
const COBALT = "var(--cobalt)";
const AMBER = "#f0a202";

function Branch() {
  return (
    <g>
      <path d="M-20 70 C 80 20, 160 140, 260 90 S 420 30, 520 80 S 640 100, 640 100" fill="none" stroke="#8a6a4f" strokeWidth="7" strokeLinecap="round" />
      {[
        [70, 46, -30],
        [140, 88, 20],
        [205, 98, -10],
        [275, 70, 35],
        [330, 64, -25],
        [400, 44, 15],
        [455, 70, -35],
        [530, 72, 25],
        [600, 90, -15],
      ].map(([x, y, r], i) => (
        <ellipse key={i} cx={x} cy={y} rx="22" ry="9" fill="#5fae6e" fillOpacity="0.85" transform={`rotate(${r} ${x} ${y})`} />
      ))}
    </g>
  );
}

function Apple({ r }: { r: number }) {
  return (
    <>
      <circle r={r} fill={RED} />
      <circle r={r * 0.32} cx={-r * 0.35} cy={-r * 0.35} fill="#fff" fillOpacity="0.35" />
    </>
  );
}

function Sighting({ s, p, intro, L }: { s: Sight; p: MotionValue<number>; intro: boolean; L: Layout }) {
  const SCENE = L.scene;
  const [tx, ty] = APPLES[s.obj]!;
  const start = 0.12 + s.card * 0.04;
  const end = start + 0.32;
  const x = useTransform(p, [start, end], [s.from[0], SCENE.x + tx]);
  const y = useTransform(p, [start, end], [s.from[1], SCENE.y + ty]);
  const r = useTransform(p, [start, end], [8, 13]);
  const box = useTransform(p, [start - 0.04, start + 0.06], [1, 0]);
  const scale = useTransform(r, (v) => v / 8);
  const order = L.sightings.indexOf(s);
  return (
    <m.g style={{ x, y }} initial={intro ? { opacity: 0 } : false} animate={{ opacity: 1 }} transition={{ duration: 0.3, delay: 0.5 + s.card * 0.12 }}>
      <m.g style={{ scale }}>
        <Apple r={8} />
      </m.g>
      <m.rect
        x={-12}
        y={-12}
        width={24}
        height={24}
        rx={4}
        fill="none"
        stroke={AMBER}
        strokeWidth={2}
        style={{ opacity: box }}
        initial={intro ? { scale: 1.8 } : false}
        animate={{ scale: 1 }}
        transition={{ type: "spring", stiffness: 420, damping: 22, delay: 0.9 + order * 0.07 }}
      />
    </m.g>
  );
}

function Marker({ obj, p, L }: { obj: number; p: MotionValue<number>; L: Layout }) {
  const SCENE = L.scene;
  const [tx, ty] = APPLES[obj]!;
  const at = 0.56 + obj * 0.025;
  const opacity = useTransform(p, [at, at + 0.06], [0, 1]);
  const scale = useTransform(p, [at, at + 0.06], [0.6, 1]);
  return (
    <g transform={`translate(${SCENE.x + tx} ${SCENE.y + ty})`}>
      <m.g style={{ opacity, scale }}>
        <circle r="20" fill="none" stroke={COBALT} strokeWidth="2.5" />
        <rect x="11" y="-30" width="22" height="18" rx="9" fill={COBALT} />
        <text x="22" y="-17" fontSize="11" fontWeight="700" textAnchor="middle" fill="#fff">
          {obj + 1}
        </text>
      </m.g>
    </g>
  );
}

function Stage({ p, intro, L }: { p: MotionValue<number>; intro: boolean; L: Layout }) {
  const { cards: CARDS, scene: SCENE } = L;
  const cardOpacity = useTransform(p, [0.16, 0.4], [1, 0]);
  const cardY = useTransform(p, [0.16, 0.4], [0, 40]);
  const sceneOpacity = useTransform(p, [0.18, 0.42], [0, 1]);
  return (
    <svg viewBox={intro ? L.viewBox : L.stillViewBox} className="h-full w-full" preserveAspectRatio="xMidYMin meet" role="img" aria-label={`Illustration: five overlapping photos of one apple branch contain ${TOTAL} apple sightings. Merged into one 3D scene they are ${UNIQUE} apples.`}>
      <defs>
        <linearGradient id="sky" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="#eef3ff" />
          <stop offset="1" stopColor="#f3faf3" />
        </linearGradient>
        <clipPath id="world-clip">
          <rect x="0" y="0" width={600} height={190} rx="18" />
        </clipPath>
        {CARDS.map((c) => (
          <clipPath key={c.i} id={`card-${c.i}`}>
            <rect x={c.x} y={c.y} width={CARD_W} height={CARD_H} rx="12" />
          </clipPath>
        ))}
      </defs>

      {CARDS.map((c) => (
        <m.g
          key={c.i}
          style={{ opacity: cardOpacity, y: cardY }}
          initial={intro ? { opacity: 0, y: 18 } : false}
          // Only for the intro: a constant `animate` would override the scroll-driven opacity when the page is still.
          animate={intro ? { opacity: 1, y: 0 } : undefined}
          transition={{ duration: 0.6, delay: 0.15 + c.i * 0.1, ease: [0.22, 1, 0.36, 1] }}
        >
          <rect x={c.x} y={c.y} width={CARD_W} height={CARD_H} rx="12" fill="url(#sky)" stroke="#d9deea" />
          <g clipPath={`url(#card-${c.i})`}>
            <g transform={`translate(${c.x + 8 - c.w0 * S} ${c.y + 10}) scale(${S})`}>
              <Branch />
            </g>
          </g>
          <text x={c.x + 10} y={c.y + CARD_H + 20} fontSize="13" fill="#5b6478">
            Photo {c.i + 1}
          </text>
          <text x={c.x + CARD_W - 10} y={c.y + CARD_H + 20} fontSize="13" fill="var(--amber)" textAnchor="end" fontWeight="600">
            {L.sightings.filter((s) => s.card === c.i).length} found
          </text>
        </m.g>
      ))}

      <m.g style={{ opacity: sceneOpacity }}>
        <g transform={`translate(${SCENE.x} ${SCENE.y})`}>
          <rect width={SCENE.w} height={SCENE.h} rx="18" fill="url(#sky)" stroke="#d9deea" />
          <g clipPath="url(#world-clip)">
            <Branch />
          </g>
        </g>
        <text x={SCENE.x + 12} y={SCENE.y + SCENE.h + 22} fontSize="13" fill="#5b6478">
          One shared 3D scene
        </text>
      </m.g>

      {L.sightings.map((s) => (
        <Sighting key={s.key} s={s} p={p} intro={intro} L={L} />
      ))}
      {APPLES.map((_, i) => (
        <Marker key={i} obj={i} p={p} L={L} />
      ))}
    </svg>
  );
}

/** The rolling tally: counts up as the photos are tagged, then down as sightings merge. */
function Tally({ p, intro }: { p: MotionValue<number>; intro: boolean }) {
  const [tagged, setTagged] = useState(intro ? 0 : TOTAL);
  useEffect(() => {
    if (!intro) return;
    const t0 = performance.now() + 900;
    let raf = 0;
    const tick = () => {
      const n = Math.min(TOTAL, Math.max(0, Math.floor((performance.now() - t0) / 70) + 1));
      setTagged(n);
      if (n < TOTAL) raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [intro]);
  const k = useTransform(p, [0.3, 0.62], [0, 1]);
  const [merge, setMerge] = useState(() => k.get());
  useMotionValueEvent(k, "change", setMerge);
  const value = Math.round(tagged - (tagged - UNIQUE) * merge);
  const done = merge > 0.98;
  return (
    <div className="flex items-end gap-4" aria-live="off">
      <p className="tabular font-display text-[clamp(3.5rem,8vw,6.5rem)] font-semibold leading-[0.85]" style={{ color: done ? "var(--cobalt)" : merge > 0 ? "var(--ink)" : "var(--amber)" }}>
        {value}
      </p>
      <div className="pb-1 text-sm leading-snug">
        <p className="font-medium">{done ? "apples, each counted once" : merge > 0 ? "merging sightings…" : "apples, if you add up the photos"}</p>
        <p className="text-muted-foreground">
          {done ? `Adding up the photos said ${TOTAL}.` : merge > 0 ? "Same apple, same spot in 3D." : "Most of them are the same apple, seen twice."}
        </p>
      </div>
    </div>
  );
}

function Intro({ demoHref }: { demoHref: string }) {
  return (
    <div>
      <h1 className="rise font-display text-[clamp(2.75rem,7vw,5.25rem)] font-semibold leading-[0.95]">
      Count it once.
    </h1>
    <p className="rise mt-5 max-w-[34rem] text-lg text-muted-foreground" style={{ animationDelay: "80ms" }}>
      Walk around anything and take a few photos. CountOnce tries to work out which apples, boxes or plants show up
      in more than one photo, so each one is counted once. It is a research prototype and is not yet reliable on real photos.
    </p>
    <div className="rise mt-7 flex flex-wrap items-center gap-3" style={{ animationDelay: "160ms" }}>
      <Link href={demoHref} className="inline-flex h-12 items-center rounded-full bg-ink px-6 font-medium text-white transition-colors hover:bg-cobalt">
        Explore the interactive demo
      </Link>
      <Link href="/research" className="inline-flex h-12 items-center rounded-full border border-border bg-white px-6 font-medium transition-colors hover:border-foreground/30">
        Read the research
      </Link>
    </div>
    </div>
  );
}

export function CountScroll({ demoHref }: { demoHref: string }) {
  const reduced = useMedia("(prefers-reduced-motion: reduce)");
  const narrow = useMedia("(max-width: 640px)");
  const L = narrow ? NARROW : WIDE;
  const ref = useRef<HTMLDivElement>(null);
  const { scrollYProgress } = useScroll({ target: ref, offset: ["start start", "end end"] });
  const still = useMotionValue(1);
  const p = reduced ? still : scrollYProgress;
  const hint = useTransform(scrollYProgress, [0, 0.08], [1, 0]);

  return (
    <section aria-label="Count it once">
      <div className="mx-auto max-w-6xl px-5 pt-10 lg:hidden">
        <Intro demoHref={demoHref} />
      </div>
      <div ref={ref} className={reduced ? "relative" : "relative h-[240vh] lg:h-[260vh]"}>
        <div className={reduced ? "" : "sticky top-24 h-[calc(100svh-6rem)] sm:top-16 sm:h-[calc(100svh-4rem)]"}>
          <div className="mx-auto grid h-full max-w-6xl grid-rows-[auto_minmax(0,1fr)] gap-6 px-5 pb-6 pt-10 sm:pt-14">
            <div className="grid gap-8 lg:grid-cols-[1.15fr_1fr] lg:items-end">
              <div className="hidden lg:block">
                <Intro demoHref={demoHref} />
              </div>
              <Tally key={reduced ? "still" : "scroll"} p={p} intro={!reduced} />
            </div>
            <div className="relative min-h-0">
              <Stage key={`${narrow ? "n" : "w"}-${reduced ? "still" : "scroll"}`} p={p} intro={!reduced} L={L} />
              {!reduced && (
                <m.p style={{ opacity: hint }} className="pointer-events-none absolute inset-x-0 bottom-0 text-center text-sm text-muted-foreground">
                  Scroll to merge the photos
                </m.p>
              )}
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
