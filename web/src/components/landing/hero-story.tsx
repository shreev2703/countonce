"use client";

import Link from "next/link";
import { useRef, type ReactNode } from "react";

import type { HeroData } from "@/lib/hero/data";

import { HeroMotion } from "./hero-motion";

function Intro({ demoHref }: { demoHref: string }) {
  return (
    <div>
      <h1 className="rise font-display text-[clamp(2.75rem,6vw,4.75rem)] font-semibold leading-[0.95]">Count it once.</h1>
      <p className="rise mt-4 max-w-[34rem] text-muted-foreground" style={{ animationDelay: "80ms" }}>
        Walk around anything and take a few photos. CountOnce tries to work out which apples, boxes or plants show up
        in more than one photo, so each one is counted once. It is a research prototype and is not yet reliable on
        real photos.
      </p>
      <div className="rise mt-5 flex flex-wrap items-center gap-3" style={{ animationDelay: "160ms" }}>
        <Link href={demoHref} className="inline-flex h-11 items-center rounded-full bg-ink px-5 text-sm font-medium text-white transition-[background-color,transform] hover:-translate-y-px hover:bg-cobalt">
          Explore the interactive demo
        </Link>
        <Link href="/research" className="inline-flex h-11 items-center rounded-full border border-border bg-white px-5 text-sm font-medium transition-[border-color,transform] hover:-translate-y-px hover:border-foreground/30">
          Read the research
        </Link>
      </div>
    </div>
  );
}

function Beat({ n, title, children }: { n: number; title: string; children: ReactNode }) {
  return (
    <li data-beat={n} className="hero-beat">
      <p className="text-xs font-semibold uppercase tracking-[0.14em] text-cobalt">Step {n + 1} of 4</p>
      <h2 className="mt-1 font-display text-xl font-semibold sm:text-2xl">{title}</h2>
      <p className="mt-1.5 text-sm text-muted-foreground sm:text-base">{children}</p>
    </li>
  );
}

/** `still` is the server-rendered SVG frame of the same scene. */
export function HeroStory({ data, demoHref, still }: { data: HeroData; demoHref: string; still: ReactNode }) {
  const ref = useRef<HTMLElement>(null);
  const firstMerged = data.merged[0];
  const inspect = `/demo/${data.sceneId}?rays=1${firstMerged ? `&obj=${firstMerged.id + 1}` : ""}`;
  return (
    <section ref={ref} aria-label="Count it once" data-testid="hero">
      <div className="mx-auto max-w-6xl px-5 pt-10 lg:hidden">
        <Intro demoHref={demoHref} />
      </div>
      <div data-hero-track className="hero-track">
        <div data-hero-sticky className="hero-sticky">
          <div className="hero-grid mx-auto max-w-6xl px-5">
            <div className="hero-copy">
              <div className="hidden lg:block">
                <Intro demoHref={demoHref} />
              </div>
              <div className="flex items-end gap-3 lg:mt-8 lg:border-t lg:border-border lg:pt-6">
                <p data-hero-tally className="tabular font-display text-5xl font-semibold leading-none text-cobalt lg:text-6xl" data-testid="hero-tally">
                  {data.unique}
                </p>
                <p data-hero-unit className="pb-1 text-sm font-medium">
                  objects, each counted once
                </p>
              </div>
              <ol className="hero-beats">
                <Beat n={0} title={`${data.photos} photos of one apple tree`}>
                  Real photos from the FruitNeRF dataset. Neighbouring shots overlap, so the same apple can be in two of
                  them.
                </Beat>
                <Beat n={1} title="Every photo gets its place in 3D">
                  The reconstruction recovers where each photo was taken and builds a point cloud of the tree.
                </Beat>
                <Beat n={2} title="Sightlines cross, duplicates merge">
                  {data.merged.length} apples were matched across photos: {data.sightings} sightings become{" "}
                  {data.unique} objects.
                </Beat>
                <Beat n={3} title={`${data.unique} counted${data.hand === null ? "" : `, ${data.hand} by hand`}`}>
                  Summing the photos gives {data.sum}, closer here than CountOnce. Merging only helps as far as matches
                  are found. <Link href={inspect} className="font-medium text-cobalt underline underline-offset-4">Inspect this run</Link>
                </Beat>
              </ol>
            </div>
            <figure className="hero-stage">
              <div data-hero-still className="hero-still">
                {still}
              </div>
              <div data-hero-deck aria-hidden className="hero-deck">
                {data.thumbs.map((t, i) => (
                  // eslint-disable-next-line @next/next/no-img-element
                  <img key={t} src={t} alt="" width={160} height={107} style={{ rotate: `${((i % 3) - 1) * 2.5}deg` }} />
                ))}
              </div>
              <canvas data-hero-canvas data-testid="hero-canvas" aria-hidden className="absolute inset-0 h-full w-full touch-pan-y opacity-0 transition-opacity duration-700" />
              <span data-hero-bar className="hero-bar" aria-hidden />
              <span data-hero-hint className="hero-hint" aria-hidden>
                Scroll to merge the photos
              </span>
            </figure>
            <ul aria-label={`The ${data.photos} photos`} className="hero-photos">
              {data.thumbs.map((t, i) => (
                <li key={t}>
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img src={t} alt={`Photo ${i + 1}`} width={160} height={107} loading="lazy" className="w-full rounded-lg" />
                </li>
              ))}
            </ul>
          </div>
        </div>
      </div>
      <HeroMotion data={data} root={ref} />
    </section>
  );
}
