"use client";

/**
 * The live 3D proof stage on the home page: the real FruitNeRF tree 1 reconstruction, its twelve
 * photos floating at their recovered camera poses, and a crop dock that shows, for the picked
 * apple, the exact pixels each photo contributed (emerald, kept) or had refused (coral, dashed).
 * Everything comes from the committed demo run (lib/hero/stage.ts).
 *
 * The 3D view (three.js and points.bin) loads only when the stage nears the viewport. Wheel zoom is
 * off so the page keeps scrolling; on touch screens the canvas takes gestures only after a tap on
 * "Explore in 3D", for the same reason.
 */
import { useQuery } from "@tanstack/react-query";
import { m } from "framer-motion";
import dynamic from "next/dynamic";
import Link from "next/link";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import type { ViewCommand } from "@/components/result-view/viewer";
import { PhotoCrop } from "@/components/result-view/photo-crop";
import { ViewerBoundary } from "@/components/result-view/viewer-boundary";
import type { StageData } from "@/lib/hero/stage";
import { MergeProgress, rollingCount, type ViewMode } from "@/lib/result-view/merge";
import { loadDemoPoints } from "@/lib/result-view/demo";
import { MAX_POINTS_PHONE, objectLabel } from "@/lib/result-view/model";
import { useMedia } from "@/lib/use-media";
import { cn } from "@/lib/utils";

const Viewer = dynamic(() => import("@/components/result-view/viewer"), {
  ssr: false,
  loading: () => <StageLoading text="Loading 3D scene…" />,
});

const COARSE = "(pointer: coarse)";
const NO_OUTLIERS = new Set<number>();

function StageLoading({ text }: { text: string }) {
  return (
    <div role="progressbar" aria-label={text} className="grid h-full place-items-center">
      <div className="flex flex-col items-center gap-3 text-sm text-muted-foreground">
        <span aria-hidden className="stage-spinner" />
        {text}
      </div>
    </div>
  );
}

const PICK_DOT: Record<string, string> = { merged: "bg-emerald", refused: "bg-coral", dense: "bg-optic" };

export function ProofStage({ data, workbenchHref }: { data: StageData; workbenchHref: string }) {
  const root = useRef<HTMLElement>(null);
  const [near, setNear] = useState(false);
  const coarse = useMedia(COARSE);
  const reduced = useMedia("(prefers-reduced-motion: reduce)");
  const [engaged, setEngaged] = useState(false);
  const [selected, setSelected] = useState<number | null>(null);
  const [hover, setHover] = useState<number | null>(null);
  const [mode, setMode] = useState<ViewMode>("merged");
  const [merge] = useState(() => new MergeProgress(1));
  const [rolling, setRolling] = useState(data.counts.unique);
  const [command, setCommand] = useState<ViewCommand>({ kind: "reset", n: 0 });
  const [camera, setCamera] = useState<number | null>(null);
  useEffect(() => () => merge.dispose(), [merge]);
  useEffect(() => merge.subscribe((p) => setRolling(rollingCount(data.counts.sightings, data.counts.unique, p))), [merge, data]);

  useEffect(() => {
    const el = root.current;
    if (!el) return;
    const io = new IntersectionObserver((entries) => entries.some((e) => e.isIntersecting) && setNear(true), { rootMargin: "800px 0px" });
    io.observe(el);
    return () => io.disconnect();
  }, []);

  const pts = useQuery({
    queryKey: ["demo-points", data.base],
    queryFn: () => loadDemoPoints(data.base),
    staleTime: Infinity,
    enabled: near,
  });

  const run = useCallback((kind: ViewCommand["kind"], id?: number) => setCommand((c) => ({ kind, id, n: c.n + 1 })), []);
  const select = useCallback(
    (id: number | null) => {
      setSelected(id);
      setCamera(null);
      if (id !== null) run("object", id);
    },
    [run],
  );
  // Open on the first curated pick once the scene is drawn, so the sightlines are there from the start.
  const opened = useRef(false);
  useEffect(() => {
    if (!pts.data || opened.current || !data.picks[0]) return;
    opened.current = true;
    const id = window.setTimeout(() => setSelected(data.picks[0]!.id), 400);
    return () => window.clearTimeout(id);
  }, [pts.data, data.picks]);

  const chooseMode = (next: ViewMode) => {
    setMode(next);
    merge.animateTo(next === "merged" ? 1 : 0, reduced, 1100);
  };

  const proof = selected === null ? null : (data.proofs[selected] ?? null);
  const camSize = useMemo(() => new Map(data.cameras.map((c) => [c.view, c])), [data.cameras]);
  const photo = useCallback(
    (view: number) => {
      const f = data.frames[view];
      if (!f) return null;
      return data.photoBase ? `${data.photoBase}/${f}.webp` : `${data.base}/thumbs/${f}.jpg`;
    },
    [data],
  );
  const live = !coarse || engaged;

  const crops = proof
    ? [
        ...proof.observations.map((o) => ({ key: o.det, view: o.view, uv: data.uv[o.det], tone: "kept" as const, note: o.errorPx === null ? "kept" : `${o.errorPx.toFixed(1)} px` })),
        ...proof.refusals.map((r) => ({ key: r.other, view: r.otherView, uv: data.uv[r.other], tone: "refused" as const, note: `✕ ${r.reprojectionPx.toFixed(0)} px` })),
      ].filter((c) => c.uv)
    : [];
  const lit = new Map<number, "kept" | "refused">();
  for (const c of crops) if (!lit.has(c.view) || c.tone === "kept") lit.set(c.view, c.tone);

  return (
    <section ref={root} id="proof-stage" aria-labelledby="stage-title" data-testid="proof-stage" className="stage-shell">
      <div aria-hidden className="stage-glow" />
      <div className="stage-frame">
        <header className="flex flex-wrap items-end justify-between gap-x-6 gap-y-4 px-5 pt-5 sm:px-7 sm:pt-6">
          <div className="min-w-0">
            <p className="eyebrow flex items-center gap-2 !text-emerald">
              <span aria-hidden className="size-1.5 rounded-full bg-emerald shadow-[0_0_10px_var(--emerald)]" />
              Real pipeline output<span className="max-sm:hidden"> · FruitNeRF tree 1</span>
            </p>
            <h2 id="stage-title" className="mt-2.5 text-[1.75rem] font-semibold leading-tight tracking-[-0.035em] sm:text-4xl">
              The proof stage
            </h2>
            <p className="mt-2 max-w-xl text-sm leading-relaxed text-muted-foreground">
              {data.counts.photos} photos floating where they were taken. Pick an apple and its sightlines fire back to the
              photos that saw it; the dock shows the exact pixels.
            </p>
          </div>
          <div role="group" aria-label="What to show" data-testid="stage-mode" data-mode={mode} className="stage-toggle">
            {(
              [
                ["sightings", "Raw sightings", "Raw", data.counts.sightings],
                ["merged", "CountOnce merged", "Merged", data.counts.unique],
              ] as const
            ).map(([key, label, short, n]) => (
              <button key={key} type="button" aria-pressed={mode === key} data-testid={`stage-mode-${key}`} onClick={() => chooseMode(key)} className={cn("relative rounded-full px-3.5 py-1.5 text-[0.8125rem] font-medium transition-colors sm:px-4", mode === key ? "text-ground" : "text-ink-2 hover:text-ink")}>
                {mode === key && <m.span aria-hidden layoutId="stage-mode-pill" className="absolute inset-0 rounded-full bg-ink shadow-[0_6px_20px_-6px_rgb(142_174_255/0.6)]" transition={{ type: "spring", stiffness: 480, damping: 38 }} />}
                <span className="relative whitespace-nowrap">
                  <span className="max-sm:hidden">{label}</span>
                  <span className="sm:hidden">{short}</span> <span className="tabular">({n})</span>
                </span>
              </button>
            ))}
          </div>
        </header>

        <div className="mt-5 grid gap-px border-t border-white/[0.08] bg-white/[0.06] lg:grid-cols-[minmax(0,1fr)_19.5rem]">
          <div className="relative min-w-0 bg-ground">
            <div className="relative aspect-[4/5] w-full sm:aspect-[16/10] lg:aspect-auto lg:h-[min(70svh,40rem)] lg:min-h-[32rem]">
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
                      selectedObject={selected}
                      hoverObject={hover}
                      highlightObject={hover ?? selected}
                      selectedCamera={camera}
                      command={command}
                      reducedMotion={reduced}
                      visible={null}
                      photos={data.counts.photos}
                      proof={proof}
                      ghost={null}
                      photoUrl={photo}
                      onSelectObject={select}
                      onHoverObject={setHover}
                      onSelectCamera={(v) => {
                        setCamera(v);
                        run("camera", v);
                      }}
                      onReady={() => undefined}
                      enableZoom={false}
                      maxLabels={8}
                      frustumScale={1.8}
                    />
                  </ViewerBoundary>
                ) : (
                  <div className="relative h-full bg-[radial-gradient(55%_60%_at_50%_45%,rgb(142_174_255/0.08),transparent)]">
                    {pts.isError ? (
                      <div className="grid h-full place-items-center">
                        <button type="button" className="btn btn-secondary btn-sm" onClick={() => void pts.refetch()}>
                          Retry 3D view
                        </button>
                      </div>
                    ) : (
                      <StageLoading text="Loading 3D scene…" />
                    )}
                  </div>
                )}
              </div>

              {/* Curated jumps. */}
              <div className="pointer-events-none absolute inset-x-3 top-3 z-10 flex gap-1.5 overflow-x-auto [scrollbar-width:none] sm:inset-x-4 sm:top-4 sm:flex-wrap" role="group" aria-label="Jump to an example">
                {data.picks.map((p) => (
                  <button
                    key={p.kind}
                    type="button"
                    data-testid={`stage-pick-${p.kind}`}
                    aria-pressed={selected === p.id}
                    onClick={() => {
                      setEngaged(true);
                      select(p.id);
                    }}
                    className={cn("stage-chip pointer-events-auto", selected === p.id && "stage-chip-on")}
                  >
                    <span aria-hidden className={cn("size-1.5 shrink-0 rounded-full", PICK_DOT[p.kind])} />
                    <span className="font-medium text-ink">{p.label}</span>
                    <span className="tabular hidden text-[0.6875rem] text-ink-2 sm:inline">{p.detail}</span>
                  </button>
                ))}
              </div>

              {/* Rolling count while the toggle animates. */}
              <div className="pointer-events-none absolute bottom-3 left-3 z-10 sm:bottom-4 sm:left-4">
                <div className="stage-readout" aria-live="polite" data-testid="stage-count">
                  <span className="eyebrow !text-[0.625rem]">{mode === "merged" ? "Counted once" : "Every photo's sightings"}</span>
                  <span className="tabular text-2xl font-medium leading-none tracking-[-0.04em] text-ink sm:text-[1.75rem]">{rolling}</span>
                </div>
              </div>
              <p className="pointer-events-none absolute bottom-4 right-4 z-10 hidden text-xs text-ink-2 sm:block">Drag to orbit · click an apple</p>

              {coarse && !engaged && pts.data && (
                // The canvas is already inert until engaged; only the button catches taps, so the chips stay usable.
                <div className="pointer-events-none absolute inset-0 z-20 grid place-items-center">
                  <button type="button" data-testid="stage-engage" onClick={() => setEngaged(true)} className="stage-chip stage-chip-on pointer-events-auto !px-4 !py-2.5 !text-sm">
                    Touch to explore in 3D
                  </button>
                </div>
              )}
              {coarse && engaged && (
                <button type="button" onClick={() => setEngaged(false)} className="stage-chip pointer-events-auto absolute bottom-3 right-3 z-20">
                  Done
                </button>
              )}
            </div>
          </div>

          <aside aria-label="Crop dock" data-testid="crop-dock" className="flex min-w-0 flex-col bg-[rgb(11_16_27/0.92)]">
            <div className="flex items-baseline justify-between gap-3 px-5 pt-4">
              <p className="eyebrow">Why it counts once</p>
              {proof && (
                <p className="tabular text-xs text-ink-2" data-testid="dock-object">
                  {objectLabel(proof.id)}
                </p>
              )}
            </div>
            {proof ? (
              <div className="flex min-h-0 flex-1 flex-col px-5 pb-5">
                <p className="mt-1.5 text-sm leading-snug text-ink" data-testid="dock-summary">
                  {proof.views.length >= 2 ? (
                    <>
                      Merged: seen in photos <span className="tabular">{proof.views.map((v) => v + 1).join(" + ")}</span>, sightlines meet at{" "}
                      <span className="tabular text-emerald">{proof.meanErrorPx?.toFixed(1) ?? "n/a"} px</span>.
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
                <ul className="mt-3.5 grid grid-cols-2 gap-2 max-lg:grid-cols-4 max-sm:grid-cols-2" data-testid="dock-crops">
                  {crops.map((c) => {
                    const cam = camSize.get(c.view);
                    const src = photo(c.view);
                    if (!cam || !src || !c.uv) return null;
                    return (
                      <li key={`${c.tone}-${c.key}`}>
                        <button
                          type="button"
                          onClick={() => {
                            setCamera(c.view);
                            run("camera", c.view);
                          }}
                          className={cn("group block w-full overflow-hidden rounded-lg text-left ring-1 transition-shadow", c.tone === "kept" ? "ring-emerald/45 hover:ring-emerald" : "ring-coral/40 hover:ring-coral")}
                          aria-label={`Photo ${c.view + 1}, ${c.tone === "kept" ? "kept" : "refused"} sighting, ${c.note}. Stand where it was taken.`}
                        >
                          <PhotoCrop src={src} uv={c.uv} width={cam.width} height={cam.height} tone={c.tone} />
                          <span className="flex items-center justify-between gap-1 bg-surface-1 px-1.5 py-1 text-[0.6875rem]">
                            <span className="tabular text-ink">P{String(c.view + 1).padStart(2, "0")}</span>
                            <span className={cn("tabular truncate", c.tone === "kept" ? "text-emerald" : "text-coral")}>{c.note}</span>
                          </span>
                        </button>
                      </li>
                    );
                  })}
                </ul>
                <div className="mt-auto pt-4">
                  <p className="eyebrow !text-[0.625rem]">All {data.counts.photos} photos</p>
                  <ol className="mt-2 grid grid-cols-6 gap-1" aria-label="Photos that saw this object">
                    {data.frames.map((f, v) => {
                      const tone = lit.get(v);
                      return (
                        <li key={f}>
                          <button
                            type="button"
                            onClick={() => {
                              setCamera(v);
                              run("camera", v);
                            }}
                            aria-label={`Photo ${v + 1}${tone ? (tone === "kept" ? ", saw this object" : ", refused match") : ""}. Stand where it was taken.`}
                            className={cn(
                              "relative block aspect-[3/2] w-full overflow-hidden rounded-[5px] ring-1 transition",
                              tone === "kept" ? "ring-emerald" : tone === "refused" ? "ring-coral" : "opacity-40 ring-white/10 hover:opacity-80",
                              camera === v && "outline outline-1 outline-offset-1 outline-optic",
                            )}
                          >
                            {/* eslint-disable-next-line @next/next/no-img-element */}
                            <img src={`${data.base}/thumbs/${f}.jpg`} alt="" width={160} height={107} loading="lazy" decoding="async" className="h-full w-full object-cover" />
                          </button>
                        </li>
                      );
                    })}
                  </ol>
                </div>
              </div>
            ) : (
              <div className="flex flex-1 flex-col justify-center px-5 pb-6 pt-3">
                <p className="text-sm leading-relaxed text-muted-foreground">
                  Pick an apple in the scene, or one of the examples, to see the photo crops that prove it was counted once.
                </p>
              </div>
            )}
          </aside>
        </div>

        <footer className="flex flex-wrap items-center justify-between gap-x-8 gap-y-4 border-t border-white/[0.08] px-5 py-4 sm:px-7">
          <dl className="flex flex-wrap gap-x-7 gap-y-2 text-sm">
            {[
              [data.counts.photos, "photos"],
              [data.counts.sightings, "sightings"],
              [data.counts.unique, "objects counted", true],
              [data.counts.hand ?? "n/a", "apples by hand"],
            ].map(([v, label, accent]) => (
              <div key={String(label)} className="flex items-baseline gap-2">
                <dd className={cn("tabular text-lg font-medium tracking-[-0.03em]", accent ? "text-optic" : "text-ink")}>{v}</dd>
                <dt className="order-last text-muted-foreground">{label}</dt>
              </div>
            ))}
          </dl>
          <Link href={selected !== null ? `${workbenchHref}?obj=${selected + 1}&rays=1` : workbenchHref} className="btn btn-primary btn-sm btn-glow" data-testid="stage-open">
            Open full workbench
            <svg aria-hidden viewBox="0 0 16 16" className="size-3.5">
              <path d="M3 8h9M8.5 4.5 12 8l-3.5 3.5" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
          </Link>
        </footer>
      </div>
    </section>
  );
}
