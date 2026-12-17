"use client";

/**
 * The 3D proof stage: the real FruitNeRF tree 1 reconstruction (points.bin, cameras, markers and
 * proofs from the committed demo run, lib/hero/stage.ts), first as a guided simulation, then, after
 * "Try it now", as a free orbit-and-pick view on the same canvas with no cut.
 *
 * Simulation, four chapters on a slow establishing orbit:
 *   01 Capture      the ring of camera positions lights up
 *   02 Detect       every photo's sightings float in 3D (the raw count)
 *   03 Triangulate  one merged object: only its two photos open, their sightlines meet, the crop card
 *                   shows the pixels and the mean error
 *   04 Verify       the refused candidate's sightline misses (coral), then the sightings collapse
 *                   into objects and the counter locks at the run's count
 * Every number shown is read from the run; nothing here is invented or re-scored.
 *
 * The chapters follow the page scroll (one passive scroll listener, read in a frame; React state
 * changes only when the chapter does). On a desktop-sized window the stage pins: it sits in a tall
 * runway with a sticky, near-full-height inner frame, so the scene stays put while the visitor scrolls
 * 01 to 04, each chapter given an equal stretch of scroll and a small dead zone at its edges, and the
 * page scrolls on past it after 04. Nothing captures the wheel: the runway is plain page height.
 * There a chapter click glides the page to that chapter's stretch, and "Skip" glides past the stage.
 * Under the chapter steps a track fills continuously with the scroll (each step owns a quarter of
 * it), and a "Step n of 4 · Scroll to advance" line with a scroll cue says that scrolling drives it.
 * Elsewhere (phones, short windows) the stage is an ordinary block: the tour advances
 * as it crosses the viewport, and a chapter click holds until the visitor scrolls into another
 * chapter's band. "Try it now" hands the scene over at once. The active chapter's sightlines and
 * crops pulse.
 *
 * The canvas renders only near the viewport and takes pointer input only after "Try it now", so the
 * page keeps scrolling on every device. It plays the same whatever the OS animation setting.
 */
import { useQuery } from "@tanstack/react-query";
import dynamic from "next/dynamic";
import Link from "next/link";
import { useCallback, useEffect, useMemo, useRef, useState, type CSSProperties, type ReactNode } from "react";

import type { ViewCommand } from "@/components/result-view/viewer";
import { PhotoCrop } from "@/components/result-view/photo-crop";
import { ViewerBoundary } from "@/components/result-view/viewer-boundary";
import type { StageData } from "@/lib/hero/stage";
import { MergeProgress, rollingCount, type ViewMode } from "@/lib/result-view/merge";
import { loadDemoPoints } from "@/lib/result-view/demo";
import { MAX_POINTS_PHONE, objectLabel } from "@/lib/result-view/model";
import { glideTo } from "@/lib/glide";
import { useMedia } from "@/lib/use-media";
import { cn } from "@/lib/utils";

const Viewer = dynamic(() => import("@/components/result-view/viewer"), {
  ssr: false,
  loading: () => <StageLoading text="Loading 3D scene…" />,
});

const NO_OUTLIERS = new Set<number>();

export const CHAPTERS = ["Capture", "Detect", "Triangulate", "Verify"] as const;

/**
 * Scroll progress through the stage, 0..1: 0 when its top reaches 65% of the viewport height, 1 when
 * its bottom reaches the bottom of the viewport. Pure, so the mapping is unit-tested.
 */
export function stageProgress(top: number, height: number, viewport: number): number {
  const span = Math.max(1, height - 0.35 * viewport);
  return Math.min(1, Math.max(0, (0.65 * viewport - top) / span));
}

/** The chapter whose band contains scroll progress `p` (four equal bands). */
export function chapterAt(p: number): number {
  return Math.min(CHAPTERS.length - 1, Math.floor(p * CHAPTERS.length));
}

/**
 * When the stage pins (a wide, tall enough window; the OS animation setting does not matter). The same query is in globals.css,
 * so the pinned layout is there from first paint; this copy drives the scroll mapping.
 */
export const PIN_QUERY = "(min-width: 1024px) and (min-height: 680px)";

/**
 * Progress through the pinned runway, 0..1: 0 as the sticky frame first fills the window (the
 * runway top at the window top), 1 as it is about to scroll away (the runway bottom at the window
 * bottom).
 */
export function runwayProgress(top: number, height: number, viewport: number): number {
  return Math.min(1, Math.max(0, -top / Math.max(1, height - viewport)));
}

/**
 * The chapter at progress `p`, given the one showing now: a step to the next or previous band waits
 * until `p` is `margin` past their shared edge, so resting the scroll on an edge never flickers
 * between two chapters. A jump of more than one band (a fast flick, a glide) is taken at once.
 */
export function chapterWithDwell(p: number, current: number, margin = 0.03): number {
  const band = chapterAt(p);
  if (Math.abs(band - current) !== 1) return band;
  const edge = Math.max(band, current) / CHAPTERS.length;
  return Math.abs(p - edge) < margin ? current : band;
}

function StageLoading({ text }: { text: string }) {
  return (
    <div role="progressbar" aria-label={text} className="grid h-full place-items-center">
      <div className="flex flex-col items-center gap-3 text-sm text-ink-2">
        <span aria-hidden className="stage-spinner" />
        {text}
      </div>
    </div>
  );
}

const PICK_DOT: Record<string, string> = { merged: "bg-emerald", refused: "bg-coral", dense: "bg-optic" };

export function ProofStage({
  data,
  workbenchHref,
  id = "proof-stage",
  heading,
  chapterText,
}: {
  data: StageData;
  workbenchHref: string;
  id?: string;
  /** Replaces the default heading block (the how-it-works page brings its own). */
  heading?: ReactNode;
  /** One line per chapter, shown under the chapter steps. */
  chapterText?: readonly string[];
}) {
  const root = useRef<HTMLElement>(null);
  const runway = useRef<HTMLDivElement>(null);
  const pinned = useMedia(PIN_QUERY);
  const [near, setNear] = useState(false);
  const [onScreen, setOnScreen] = useState(false);
  const [live, setLive] = useState(false);
  const [chapter, setChapter] = useState(0);
  const [selected, setSelected] = useState<number | null>(null);
  const [hover, setHover] = useState<number | null>(null);
  const [mode, setMode] = useState<ViewMode>("sightings");
  const [merge] = useState(() => new MergeProgress(0));
  const [rolling, setRolling] = useState(data.counts.sightings);
  const [command, setCommand] = useState<ViewCommand>({ kind: "reset", n: 0 });
  const [camera, setCamera] = useState<number | null>(null);
  useEffect(() => () => merge.dispose(), [merge]);
  useEffect(() => merge.subscribe((p) => setRolling(rollingCount(data.counts.sightings, data.counts.unique, p))), [merge, data]);

  useEffect(() => {
    const el = root.current;
    if (!el) return;
    const pre = new IntersectionObserver((e) => e.some((x) => x.isIntersecting) && setNear(true), { rootMargin: "900px 0px" });
    const vis = new IntersectionObserver((e) => setOnScreen(e.some((x) => x.isIntersecting)), { rootMargin: "120px 0px" });
    pre.observe(el);
    vis.observe(el);
    return () => {
      pre.disconnect();
      vis.disconnect();
    };
  }, []);

  const pts = useQuery({
    queryKey: ["demo-points", data.base],
    queryFn: () => loadDemoPoints(data.base),
    staleTime: Infinity,
    enabled: near,
  });

  const run = useCallback((kind: ViewCommand["kind"], obj?: number) => setCommand((c) => ({ kind, id: obj, n: c.n + 1 })), []);
  const merged = data.picks.find((p) => p.kind === "merged") ?? data.picks[0];
  const shown = chapter;

  /** Scroll progress right now: through the runway when pinned, else across the viewport. */
  const progressNow = useCallback(() => {
    const el = pinned ? runway.current : root.current;
    if (!el) return 0;
    const r = el.getBoundingClientRect();
    return pinned ? runwayProgress(r.top, r.height, window.innerHeight) : stageProgress(r.top, r.height, window.innerHeight);
  }, [pinned]);
  /** The chapter band the stage is in right now (read synchronously, so a click never races a frame). */
  const bandNow = useCallback(() => chapterAt(progressNow()), [progressNow]);
  /** The band a chapter was clicked in; scroll takes the tour back once it leaves that band. */
  const heldIn = useRef<number | null>(null);
  /**
   * Pinned: a chapter click glides the page; the bands it passes on the way are not shown. Cleared
   * when the glide lands or is cut short (a wheel, key or touch), so the scroll takes over at once.
   */
  const glide = useRef<{ chapter: number } | null>(null);

  /** The track under the chapter steps: written straight to the DOM, so scrolling costs no render. */
  const setTrack = useCallback((p: number) => runway.current?.style.setProperty("--tour-p", p.toFixed(4)), []);

  // The tour follows the scroll until "Try it now".
  useEffect(() => {
    if (live) return;
    let raf = 0;
    const read = () => {
      raf = 0;
      if (pinned) {
        const p = progressNow();
        setTrack(p);
        const g = glide.current;
        if (g) {
          if (chapterAt(p) !== g.chapter) return;
          glide.current = null;
        }
        setChapter((c) => chapterWithDwell(p, c));
        return;
      }
      const p = progressNow();
      const band = chapterAt(p);
      if (heldIn.current !== null) {
        if (band === heldIn.current) return;
        heldIn.current = null;
      }
      setTrack(p);
      setChapter((c) => (c === band ? c : band));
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
  }, [live, pinned, progressNow, setTrack]);

  // Each chapter's merge state: sightings apart, then collapsing into objects once the refused
  // sightline has been seen in Verify.
  useEffect(() => {
    if (live || !pts.data) return;
    if (shown === CHAPTERS.length - 1) {
      const t = window.setTimeout(() => merge.animateTo(1, false, 1600), 1800);
      return () => window.clearTimeout(t);
    }
    merge.animateTo(0, merge.value === 0, 700);
  }, [shown, live, pts.data, merge]);

  /** Scroll the page so the runway sits at progress `p` (pinned layout only). */
  const glideToProgress = (p: number) => {
    const el = runway.current;
    if (!el) return Promise.resolve();
    return glideTo(el.getBoundingClientRect().top + window.scrollY + (el.offsetHeight - window.innerHeight) * p);
  };

  const pickChapter = (c: number) => {
    if (pinned) {
      // The middle of the chapter's stretch, so a small nudge either way keeps it.
      const g = { chapter: c };
      glide.current = g;
      setChapter(c);
      void glideToProgress((c + 0.5) / CHAPTERS.length).then(() => {
        if (glide.current !== g) return;
        // Cut short outside its band: hand the tour back to wherever the page stopped.
        glide.current = null;
        setChapter((now) => chapterWithDwell(progressNow(), now));
      });
      return;
    }
    heldIn.current = bandNow();
    setTrack((c + 0.5) / CHAPTERS.length);
    setChapter(c);
  };

  const tryNow = () => {
    glide.current = null;
    setLive(true);
    setMode("merged");
    setCamera(null);
    merge.animateTo(1, false, 900);
    setSelected(shown >= 2 && merged ? merged.id : (selected ?? merged?.id ?? null));
  };
  /** Past the runway's end: the next section lands at the top of the window. */
  const skip = () => {
    const el = runway.current;
    if (!el) return;
    glide.current = null;
    void glideTo(el.getBoundingClientRect().bottom + window.scrollY);
  };

  const replay = () => {
    heldIn.current = null;
    glide.current = null;
    setLive(false);
    setChapter(bandNow());
    setMode("sightings");
    setHover(null);
    setCamera(null);
    run("reset");
  };

  const select = useCallback((obj: number | null) => {
    setSelected(obj);
    setCamera(null);
  }, []);
  const chooseMode = (next: ViewMode) => {
    setMode(next);
    merge.animateTo(next === "merged" ? 1 : 0, false, 1100);
  };

  /** The tour focuses the merged pick from Triangulate on; after "Try it now" the visitor picks. */
  const focus = live ? selected : shown >= 2 && merged ? merged.id : null;
  const proof = focus === null ? null : (data.proofs[focus] ?? null);
  const camSize = useMemo(() => new Map(data.cameras.map((c) => [c.view, c])), [data.cameras]);
  const photo = useCallback(
    (view: number) => {
      const f = data.frames[view];
      if (!f) return null;
      return data.photoBase ? `${data.photoBase}/${f}.webp` : `${data.base}/thumbs/${f}.jpg`;
    },
    [data],
  );

  // What the tour shows of the focused object: sightlines in chapter 3, the refusal from chapter 4.
  const refusalsShown = live ? 1 : shown >= 3 ? 1 : 0;
  const crops = proof
    ? [
        ...proof.observations.map((o) => ({ key: o.det, view: o.view, uv: data.uv[o.det], tone: "kept" as const, note: o.errorPx === null ? "kept" : `${o.errorPx.toFixed(1)} px` })),
        ...proof.refusals
          .slice(0, refusalsShown)
          .map((r) => ({ key: r.other, view: r.otherView, uv: data.uv[r.other], tone: "refused" as const, note: `✕ ${r.reprojectionPx.toFixed(0)} px` })),
      ].filter((c) => c.uv)
    : [];
  const showCount = live || shown >= 1;
  const locked = rolling === data.counts.unique;
  const caption = [
    `${data.counts.photos} photos, taken along one arc around the tree`,
    `${data.counts.sightings} raw sightings: every photo's detections, placed in 3D`,
    proof ? `Object ${objectLabel(proof.id)}: ${proof.views.length} photos, sightlines meet at ${proof.meanErrorPx?.toFixed(1) ?? "n/a"} px` : "One object, two photos",
    proof?.refusals[0] ? `A candidate from photo ${proof.refusals[0].otherView + 1} misses by ${proof.refusals[0].reprojectionPx.toFixed(0)} px: refused` : "Refused matches are kept with their reason",
  ];

  return (
    <div ref={runway} className="stage-runway" data-testid="stage-runway" data-pinned={pinned ? "true" : "false"}>
      <section ref={root} id={id} aria-labelledby={`${id}-title`} data-testid="proof-stage" data-nav-theme="dark" data-live={live ? "true" : "false"} className="stage theme-film">
        <div className="mx-auto max-w-[80rem] px-5 sm:px-8">
          {heading ?? (
            <header className="stage-head">
              <p className="stage-eyebrow">
                <span aria-hidden className="size-1.5 rounded-full bg-emerald" />
                Real pipeline output · Example: FruitNeRF tree 1 (apples)
              </p>
              <h2 id={`${id}-title`} className="stage-title">
                Pick any object. See every photo that saw it.
              </h2>
              <p className="stage-lede">
                The same steps run on whatever you ask it to count. Here, the real reconstruction of an apple tree and its{" "}
                {data.counts.photos} camera positions: watch one apple get counted once, then take the controls.
              </p>
            </header>
          )}
        </div>

        <div className="stage-grid">
          <div className="stage-view">
            <div className={cn("absolute inset-0", !live && "pointer-events-none")} data-testid="stage-canvas">
              {pts.data ? (
                <ViewerBoundary>
                  <Viewer
                    xyz={pts.data.xyz}
                    rgb={pts.data.rgb}
                    maxPoints={MAX_POINTS_PHONE}
                    markers={data.markers}
                    cameras={data.cameras}
                    rejected={[]}
                    showRejected={false}
                    showCameras
                    sightings={data.sightings}
                    merge={merge}
                    outliers={NO_OUTLIERS}
                    selectedObject={focus}
                    hoverObject={live ? hover : null}
                    highlightObject={live ? (hover ?? focus) : focus}
                    selectedCamera={live ? camera : null}
                    command={command}
                    visible={null}
                    photos={data.counts.photos}
                    proof={proof}
                    ghost={null}
                    photoUrl={photo}
                    onSelectObject={live ? select : () => undefined}
                    onHoverObject={live ? setHover : () => undefined}
                    onSelectCamera={(v) => {
                      setCamera(v);
                      run("camera", v);
                    }}
                    onReady={() => undefined}
                    enableZoom={false}
                    interactive={live}
                    autoRotate={!live}
                    camerasLit={!live && shown === 0}
                    refusalsShown={refusalsShown}
                    pulseRays={!live && shown >= 2}
                    frustumScale={1.6}
                    paused={!onScreen}
                  />
                </ViewerBoundary>
              ) : pts.isError ? (
                <div className="grid h-full place-items-center">
                  <button type="button" className="stage-btn" onClick={() => void pts.refetch()}>
                    Retry 3D view
                  </button>
                </div>
              ) : (
                <StageLoading text="Loading 3D scene…" />
              )}
            </div>

            {/* Tour: chapter steps and what this chapter shows. */}
            {!live && (
              <div className="stage-tour">
                <div className="stage-steps">
                  <ol
                    className="stage-chapters"
                    aria-label="Simulation chapters"
                    data-testid="stage-chapters"
                    style={{ "--stage-step": shown / (CHAPTERS.length - 1) } as CSSProperties}
                  >
                    {CHAPTERS.map((c, i) => (
                      <li key={c}>
                        <button
                          type="button"
                          data-testid={`stage-chapter-${i + 1}`}
                          aria-current={shown === i ? "step" : undefined}
                          data-done={i < shown ? "true" : undefined}
                          onClick={() => pickChapter(i)}
                          className="stage-chapter"
                        >
                          <span className="tabular">0{i + 1}</span>
                          <span>{c}</span>
                        </button>
                      </li>
                    ))}
                  </ol>
                  <div className="stage-track" aria-hidden data-testid="stage-track">
                    <span className="stage-track-fill" />
                  </div>
                  <p className="stage-hint" data-testid="stage-hint">
                    <span className="tabular">
                      Step {shown + 1} of {CHAPTERS.length}
                    </span>
                    <span aria-hidden className="stage-hint-dot" />
                    <span>{shown < CHAPTERS.length - 1 ? "Scroll to advance" : "Scroll to continue"}</span>
                    <span aria-hidden className="stage-hint-cue" />
                  </p>
                </div>
                <p key={shown} className="stage-caption" aria-live="polite" data-testid="stage-caption">
                  <span className="stage-caption-step tabular">0{shown + 1}</span>
                  {chapterText?.[shown] ?? caption[shown]}
                </p>
              </div>
            )}

            {/* Rolling count: sightings collapsing into objects. */}
            {showCount && (
              <div className="stage-readout" aria-live="polite" data-testid="stage-count" data-locked={locked ? "true" : "false"}>
                <span className="stage-readout-label">{locked ? "Counted once" : "Raw sightings"}</span>
                <span className="tabular stage-readout-num">{rolling}</span>
              </div>
            )}

            {/* Interactive HUD: curated jumps and the raw / merged toggle. */}
            {live && (
              <div className="stage-hud" role="group" aria-label="Explore the scene">
                <div className="stage-hud-picks" role="group" aria-label="Jump to an example">
                  {data.picks.map((p) => (
                    <button
                      key={p.kind}
                      type="button"
                      data-testid={`stage-pick-${p.kind}`}
                      aria-pressed={selected === p.id}
                      onClick={() => select(p.id)}
                      className={cn("stage-hud-btn", selected === p.id && "stage-hud-btn-on")}
                      title={p.detail}
                    >
                      <span aria-hidden className={cn("size-1.5 shrink-0 rounded-full", PICK_DOT[p.kind])} />
                      {p.label}
                    </button>
                  ))}
                </div>
                <div role="group" aria-label="What to show" data-testid="stage-mode" data-mode={mode} className="stage-hud-toggle">
                  {(
                    [
                      ["sightings", "Raw", data.counts.sightings],
                      ["merged", "Merged", data.counts.unique],
                    ] as const
                  ).map(([key, label, n]) => (
                    <button key={key} type="button" aria-pressed={mode === key} data-testid={`stage-mode-${key}`} onClick={() => chooseMode(key)} className={cn("stage-hud-btn", mode === key && "stage-hud-btn-on")}>
                      {label} <span className="tabular">{n}</span>
                    </button>
                  ))}
                </div>
              </div>
            )}
          </div>

          <aside aria-label="Crop proof" data-testid="crop-dock" className="stage-dock">
            <div className="flex items-baseline justify-between gap-3">
              <p className="stage-dock-title">Why it counts once</p>
              {proof && (
                <p className="tabular text-xs text-ink-2" data-testid="dock-object">
                  {objectLabel(proof.id)}
                </p>
              )}
            </div>
            {proof ? (
              <>
                <p className="mt-2 text-sm leading-snug text-ink" data-testid="dock-summary">
                  {proof.views.length >= 2 ? (
                    <>
                      Merged: seen in photos <span className="tabular">{proof.views.map((v) => v + 1).join(" + ")}</span>, sightlines meet at{" "}
                      <span className="tabular text-emerald">{proof.meanErrorPx?.toFixed(1) ?? "n/a"} px</span>.
                      {refusalsShown > 0 && proof.refusals[0] && (
                        <>
                          {" "}
                          A candidate from photo <span className="tabular">{proof.refusals[0].otherView + 1}</span> was refused at{" "}
                          <span className="tabular text-coral">{proof.refusals[0].reprojectionPx.toFixed(1)} px</span>.
                        </>
                      )}
                    </>
                  ) : (
                    <>
                      Seen once, in photo <span className="tabular">{proof.views[0]! + 1}</span>
                      {proof.refusals[0] ? (
                        <>
                          . A match from photo <span className="tabular">{proof.refusals[0].otherView + 1}</span> was refused at{" "}
                          <span className="tabular text-coral">{proof.refusals[0].reprojectionPx.toFixed(1)} px</span>.
                        </>
                      ) : (
                        "; nothing else lined up."
                      )}
                    </>
                  )}
                </p>
                <ul className="stage-crops" data-testid="dock-crops">
                  {crops.map((c) => {
                    const cam = camSize.get(c.view);
                    const src = photo(c.view);
                    if (!cam || !src || !c.uv) return null;
                    return (
                      <li key={`${c.tone}-${c.key}`}>
                        <button
                          type="button"
                          disabled={!live}
                          onClick={() => {
                            setCamera(c.view);
                            run("camera", c.view);
                          }}
                          className={cn(
                            "stage-crop",
                            c.tone === "kept" ? "ring-emerald/50" : "ring-coral/50",
                            !live && ((shown === 2 && c.tone === "kept") || (shown === 3 && c.tone === "refused")) && "stage-crop-pulse",
                          )}
                          aria-label={`Photo ${c.view + 1}, ${c.tone === "kept" ? "kept" : "refused"} sighting, ${c.note}. Stand where it was taken.`}
                        >
                          <PhotoCrop src={src} uv={c.uv} width={cam.width} height={cam.height} tone={c.tone} />
                          <span className="stage-crop-meta">
                            <span className="tabular text-ink">P{String(c.view + 1).padStart(2, "0")}</span>
                            <span className={cn("tabular truncate", c.tone === "kept" ? "text-emerald" : "text-coral")}>{c.note}</span>
                          </span>
                        </button>
                      </li>
                    );
                  })}
                </ul>
              </>
            ) : (
              <p className="mt-2 text-sm leading-relaxed text-ink-2">
                {live ? "Pick an object in the scene, or one of the examples below it." : "The crops behind one merged object appear here as the tour reaches it."}
              </p>
            )}
            <dl className="stage-facts">
              {[
                [data.counts.photos, "photos"],
                [data.counts.sightings, "raw sightings"],
                [data.counts.unique, "counted once"],
                [data.counts.hand ?? "n/a", "by hand"],
              ].map(([v, label]) => (
                <div key={String(label)}>
                  <dd className="tabular">{v}</dd>
                  <dt>{label}</dt>
                </div>
              ))}
            </dl>
          </aside>
        </div>

        <div className="mx-auto flex max-w-[80rem] flex-wrap items-center gap-x-6 gap-y-3 px-5 pt-5 sm:px-8">
          {live ? (
            <button type="button" onClick={replay} className="stage-btn" data-testid="stage-replay">
              Replay the tour
            </button>
          ) : (
            <button type="button" onClick={tryNow} className="stage-btn stage-btn-primary" data-testid="stage-try" disabled={!pts.data}>
              Try it now
            </button>
          )}
          <Link href={focus !== null ? `${workbenchHref}?obj=${focus + 1}&rays=1` : workbenchHref} className="stage-link" data-testid="stage-open">
            Open full workbench
          </Link>
          <p className="text-xs text-ink-2 sm:ml-auto">
            {live ? "Drag to orbit · click an object" : pinned ? "Scroll to step through · guided simulation of the real run" : "Guided simulation of the real run"}
          </p>
          {pinned && (
            <button type="button" onClick={skip} className="stage-link stage-skip" data-testid="stage-skip" aria-label="Skip past the 3D stage">
              Skip <span aria-hidden>↓</span>
            </button>
          )}
        </div>
      </section>
    </div>
  );
}
