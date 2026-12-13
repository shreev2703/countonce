"use client";

import { FruitNerfAttribution } from "@/components/attribution";
import { useQuery } from "@tanstack/react-query";
import { m } from "framer-motion";
import dynamic from "next/dynamic";
import Link from "next/link";
import { useCallback, useEffect, useMemo, useRef, useState, type ComponentProps } from "react";
import type * as THREE from "three";

import { MergeProgress, type ViewMode } from "@/lib/result-view/merge";
import { loadDemoPoints, type DemoScene } from "@/lib/result-view/demo";
import {
  buildCameras,
  buildDetections,
  CHIP_BAR_MAX,
  DEPTH_ERROR_TIP,
  depthOutliers,
  MAX_POINTS_DESKTOP,
  MAX_POINTS_PHONE,
  objectLabel,
  stepObject,
} from "@/lib/result-view/model";
import { autopsy as runAutopsy, buildProofs, countsAt, formatDeepLink, parseDeepLink, photoCounts, seenByFirst, type Lens } from "@/lib/result-view/proof";
import { useMedia } from "@/lib/use-media";
import { MotionProvider } from "@/components/motion/motion-provider";
import { cn } from "@/lib/utils";

import { ObjectNavigator } from "./object-navigator";
import { CountCard } from "./count-card";
import { ExportMenu } from "./export-menu";
import { ProofDrawer } from "./proof-drawer";
import { Workbench } from "./workbench";
import { Legend } from "./legend";
import { PhotoCrop } from "./photo-crop";
import { PhotoTile } from "./photo-tile";
import { ExplainTab, PhotosTab, TechnicalDetails, WarningsTab, type PanelCtx } from "./panels";
import type { ViewCommand } from "./viewer";
import { ViewerBoundary } from "./viewer-boundary";

const Viewer = dynamic(() => import("./viewer"), {
  ssr: false,
  loading: () => (
    <div role="progressbar" aria-label="Loading 3D scene" className="grid h-full place-items-center text-sm text-muted-foreground">
      Loading 3D scene…
    </div>
  ),
});

const NARROW_QUERY = "(max-width: 639px)";
const PHONE_QUERY = "(pointer: coarse), (max-width: 767px)";

/**
 * Media queries are read here, in a client-only mount. Reading them in the page component made the
 * server value differ on phones, which forced a second synchronous render during hydration.
 */
function LiveViewer(props: Omit<ComponentProps<typeof Viewer>, "maxPoints" | "reducedMotion">) {
  const phone = useMedia(PHONE_QUERY);
  const reducedMotion = useMedia("(prefers-reduced-motion: reduce)");
  return <Viewer {...props} maxPoints={phone ? MAX_POINTS_PHONE : MAX_POINTS_DESKTOP} reducedMotion={reducedMotion} />;
}

const TABS = ["Explain", "Warnings"] as const;
type Tab = (typeof TABS)[number];

export function ResultsExperience({ scene }: { scene: DemoScene }) {
  const sceneId = decodeURIComponent(scene.base.split("/").pop() ?? "");
  // The 3D viewer (three.js, ~0.4 MB of JS) and points.bin load only once activated: on a click, on
  // the first object/camera selection, or automatically after the page is idle on desktop.
  const [view3d, setView3d] = useState(false);
  const pts = useQuery({
    queryKey: ["demo-points", scene.base],
    queryFn: () => loadDemoPoints(scene.base),
    staleTime: Infinity,
    enabled: view3d,
  });

  const [tab, setTab] = useState<Tab>("Explain");
  const [selectedObject, setSelectedObject] = useState<number | null>(null);
  const [hoverObject, setHoverObject] = useState<number | null>(null);
  const [selectedCamera, setSelectedCamera] = useState<number | null>(null);
  const [photoMode, setPhotoMode] = useState<number | null>(null);
  const [mode, setMode] = useState<ViewMode>("merged");
  const [merge] = useState(() => new MergeProgress(1));
  useEffect(() => () => merge.dispose(), [merge]);
  const [showRejected, setShowRejected] = useState(false);
  const [command, setCommand] = useState<ViewCommand>({ kind: "reset", n: 0 });
  const glRef = useRef<THREE.WebGLRenderer | null>(null);
  const frameRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (view3d || window.matchMedia(PHONE_QUERY).matches) return;
    let id = 0;
    const arm = () => {
      id = window.setTimeout(() => setView3d(true), 1200);
    };
    if (document.readyState === "complete") arm();
    else window.addEventListener("load", arm, { once: true });
    return () => {
      window.removeEventListener("load", arm);
      window.clearTimeout(id);
    };
  }, [view3d]);

  useEffect(() => {
    if (photoMode === null) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setPhotoMode(null);
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [photoMode]);

  const cameras = useMemo(() => buildCameras(scene.result), [scene]);
  // Many cameras clutter the scene, so they start hidden past this count.
  const [camerasOverride, setCamerasOverride] = useState<boolean | null>(null);
  // Cameras carry their photos as textured planes, so they start visible unless there are very many.
  const showCameras = camerasOverride ?? cameras.length <= 24;
  const detections = useMemo(() => buildDetections(scene.result), [scene]);
  const sightings = useMemo(() => detections.filter((d) => d.objectId !== null), [detections]);
  const uvById = useMemo(() => new Map(detections.map((d) => [d.id, d.uv])), [detections]);
  /** The sharpest photo the scene ships for a view: 1024 px when exported, else the thumb. */
  const photoSrc = useCallback(
    (view: number) => {
      const f = scene.manifest.frames[view];
      return scene.photoBase ? `${scene.photoBase}/${f}.webp` : `${scene.base}/thumbs/${f}.jpg`;
    },
    [scene],
  );
  const reducedMotion = useMedia("(prefers-reduced-motion: reduce)");
  const chooseMode = useCallback(
    (next: ViewMode) => {
      setMode(next);
      setView3d(true);
      merge.animateTo(next === "merged" ? 1 : 0, reducedMotion);
    },
    [merge, reducedMotion],
  );
  const rejected = useMemo(() => detections.filter((d) => d.status === "rejected"), [detections]);
  const ids = useMemo(() => scene.markers.markers.map((m) => m.id), [scene]);
  const highlightObject = hoverObject ?? selectedObject;

  const proofs = useMemo(() => buildProofs(scene.result), [scene]);
  const autopsy = useMemo(() => runAutopsy(scene.result, proofs), [scene, proofs]);
  const counts = useMemo(() => photoCounts(scene.result, scene.comparison, scene.manifest.gt_count), [scene]);
  const nPhotos = cameras.length;
  const [kValue, setK] = useState<number | null>(null);
  const k = kValue ?? nPhotos;
  const [lens, setLens] = useState<Lens>("all");
  const [rays, setRays] = useState(true);
  const [ghost, setGhost] = useState(false);
  /** Ids passing the lens and the photo scrubber. */
  const shownIds = useMemo(() => {
    const seen = seenByFirst(proofs, k);
    return autopsy.ids[lens].filter((id) => seen.has(id));
  }, [proofs, autopsy, lens, k]);
  const visible = useMemo(() => (lens === "all" && k === nPhotos ? null : new Set(shownIds)), [lens, k, nPhotos, shownIds]);
  const selectedProof = selectedObject === null ? null : (proofs.get(selectedObject) ?? null);
  const outliers = useMemo(() => (pts.data ? depthOutliers(pts.data.xyz, scene.markers.markers) : new Set<number>()), [pts.data, scene]);
  const narrow = useMedia(NARROW_QUERY);
  const [moreOpen, setMoreOpen] = useState(false);
  const [railOpen, setRailOpen] = useState(true);
  /** Overlays inside the stage keep clear of the inspector rail when it is open (desktop only). */
  const clearRail = railOpen ? "lg:right-[24.75rem]" : "";

  const run = useCallback((kind: ViewCommand["kind"], id?: number) => {
    setView3d(true);
    setCommand((c) => ({ kind, id, n: c.n + 1 }));
  }, []);
  const selectObject = useCallback(
    (id: number | null) => {
      setSelectedObject(id);
      if (id !== null) run("object", id);
    },
    [run],
  );
  const selectCamera = useCallback(
    (view: number | null) => {
      setSelectedCamera(view);
      if (view !== null) run("camera", view);
      else run("reset");
    },
    [run],
  );

  /** Changing the scrubber or lens drops a selection that would no longer be drawn. */
  const restrict = (nextLens: Lens, nextK: number) => {
    setLens(nextLens);
    setK(nextK);
    if (selectedObject === null) return;
    const views = proofs.get(selectedObject)?.views ?? [];
    if (!autopsy.ids[nextLens].includes(selectedObject) || !views.some((v) => v < nextK)) setSelectedObject(null);
  };
  const toggleGhost = (on: boolean) => {
    setGhost(on);
    setView3d(true);
    run(on ? "ghost" : "reset");
  };

  // Deep links (?obj=&k=&rays=&lens=&ghost=) are read once, after hydration, then kept current.
  const [linked, setLinked] = useState(false);
  useEffect(() => {
    const raf = requestAnimationFrame(() => {
      const link = parseDeepLink(window.location.search, nPhotos, [...proofs.keys()]);
      if (link.k !== null) setK(link.k);
      setLens(link.lens);
      setRays(link.rays);
      if (link.ghost && scene.nextView) {
        setGhost(true);
        run("ghost");
      }
      if (link.obj !== null) selectObject(link.obj);
      setLinked(true);
    });
    return () => cancelAnimationFrame(raf);
  }, [nPhotos, proofs, scene, run, selectObject]);
  useEffect(() => {
    if (!linked) return;
    const next = formatDeepLink({ obj: selectedObject, k, rays, lens, ghost }, nPhotos);
    if (next !== window.location.search) window.history.replaceState(window.history.state, "", `${window.location.pathname}${next}${window.location.hash}`);
  }, [linked, selectedObject, k, rays, lens, ghost, nPhotos]);

  const onKeyDown = (e: React.KeyboardEvent) => {
    if ((e.target as HTMLElement).closest("select, input")) return;
    if (e.key === "ArrowRight" || e.key === "ArrowDown") {
      e.preventDefault();
      selectObject(stepObject(shownIds, selectedObject, 1));
    } else if (e.key === "ArrowLeft" || e.key === "ArrowUp") {
      e.preventDefault();
      selectObject(stepObject(shownIds, selectedObject, -1));
    } else if (e.key === "Escape") {
      setPhotoMode(null);
      setSelectedObject(null);
      if (selectedCamera !== null) selectCamera(null);
    } else if (e.key.toLowerCase() === "t") run("top");
    else if (e.key.toLowerCase() === "r") {
      setSelectedCamera(null);
      run("reset");
    }
  };

  const screenshot = () => {
    const gl = glRef.current;
    if (!gl) return;
    const a = document.createElement("a");
    a.href = gl.domElement.toDataURL("image/png");
    a.download = `${sceneId}-view.png`;
    a.click();
  };
  const fullscreen = () => {
    if (document.fullscreenElement) void document.exitFullscreen();
    else void frameRef.current?.requestFullscreen?.();
  };
  const onReady = useCallback((gl: THREE.WebGLRenderer) => {
    glRef.current = gl;
  }, []);

  const ctx: PanelCtx = {
    scene,
    cameras,
    detections,
    selectedObject,
    highlightObject,
    onSelectObject: selectObject,
    onHoverObject: setHoverObject,
  };
  const itemCls = narrow ? "glass-btn w-full rounded-lg text-left" : "glass-btn rounded-full";
  const toolbarExtras = (
    <>
      <button type="button" role={narrow ? "menuitem" : undefined} className={itemCls} onClick={screenshot} disabled={!pts.data}>Screenshot</button>
      <button type="button" role={narrow ? "menuitem" : undefined} className={itemCls} onClick={fullscreen}>Fullscreen</button>
      {cameras.length > 0 && (
        <label className="flex items-center gap-1.5 px-2 py-1 text-sm">
          <input type="checkbox" checked={showCameras} onChange={(e) => setCamerasOverride(e.target.checked)} />
          Show cameras
        </label>
      )}
      {rejected.length > 0 && (
        <label className="flex items-center gap-1.5 px-2 py-1 text-sm">
          <input type="checkbox" checked={showRejected} onChange={(e) => setShowRejected(e.target.checked)} />
          Show discarded ({rejected.length})
        </label>
      )}
    </>
  );
  const photoCam = photoMode !== null ? cameras.find((c) => c.view === photoMode) : undefined;
  const photoFrame = photoCam ? scene.manifest.frames[photoCam.view] : undefined;
  const camPhoto = selectedCamera !== null ? scene.manifest.frames[selectedCamera] : null;

  return (
    <MotionProvider>
      <div className="mx-auto flex max-w-[96rem] flex-col gap-5 px-3 py-6 sm:px-5">
        <header className="relative flex flex-wrap items-end justify-between gap-3 px-1">
          <div>
            <p className="eyebrow">
              <Link href="/demo" className="transition-colors hover:text-foreground">
                Demo
              </Link>
              <span aria-hidden> / </span>
              <span>Proof workbench</span>
            </p>
            <h1 className="mt-2 text-3xl font-semibold tracking-[-0.04em] first-letter:uppercase sm:text-4xl">{scene.manifest.label}</h1>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <p className="rounded-full border border-border px-3 py-1 text-xs text-muted-foreground" data-testid="honesty">
              Precomputed example.
              {scene.provenance.synthetic && " This is a synthetic test scene, not a real photo capture."}
            </p>
            <ExportMenu scene={scene} cameras={cameras} proofs={proofs} autopsy={autopsy} />
          </div>
        </header>
        {scene.provenance.fruitnerf && <FruitNerfAttribution className="px-1" />}

        <div className="relative">
          <section aria-label="3D viewer" className="flex min-w-0 flex-col gap-3">
            <div ref={frameRef} className="relative h-[64svh] min-h-96 w-full overflow-hidden rounded-[22px] border border-border bg-ground shadow-[0_40px_80px_-40px_rgb(0_0_0/0.8)] lg:h-[calc(100svh-14.75rem)] lg:min-h-[38rem]">
              <div
                tabIndex={0}
                role="application"
                aria-label={`3D view of ${scene.markers.markers.length} counted objects. Arrow keys step through objects, T top view, R reset, Escape clears.`}
                onKeyDown={onKeyDown}
                data-testid="viewer"
                data-selected={selectedObject ?? ""}
                data-camera={selectedCamera ?? ""}
                className="relative h-full w-full"
              >
                {!pts.data ? (
                  <div className="grid h-full place-items-center p-6 text-center" data-testid="viewer-poster">
                    <div className="flex max-w-sm flex-col items-center gap-3">
                      <p className="text-sm text-muted-foreground">
                        {view3d && !pts.isError
                          ? "Loading 3D scene…"
                          : "The 3D view loads on request so the count and photos appear fast."}
                      </p>
                      {pts.isError && <p role="alert" className="text-sm">Could not load the 3D points.</p>}
                      <button
                        type="button"
                        className="btn btn-primary btn-sm disabled:opacity-50"
                        disabled={view3d && !pts.isError}
                        onClick={() => (pts.isError ? void pts.refetch() : setView3d(true))}
                      >
                        {pts.isError ? "Retry 3D view" : "Load 3D view"}
                      </button>
                    </div>
                  </div>
                ) : (
                  <ViewerBoundary>
                    <LiveViewer
                      xyz={pts.data.xyz}
                      rgb={pts.data.rgb}
                      markers={scene.markers.markers}
                      cameras={cameras}
                      rejected={rejected}
                      showRejected={showRejected}
                      showCameras={showCameras}
                      sightings={sightings}
                      merge={merge}
                      outliers={outliers}
                      selectedObject={selectedObject}
                      hoverObject={hoverObject}
                      highlightObject={highlightObject}
                      selectedCamera={selectedCamera}
                      command={command}
                      visible={visible}
                      photos={k}
                      proof={rays ? selectedProof : null}
                      ghost={ghost ? scene.nextView : null}
                      onSelectObject={selectObject}
                      onHoverObject={setHoverObject}
                      onSelectCamera={selectCamera}
                      onReady={onReady}
                      photoUrl={(view) => (scene.manifest.frames[view] ? photoSrc(view) : null)}
                    />
                  </ViewerBoundary>
                )}
                {camPhoto && (
                  // eslint-disable-next-line @next/next/no-img-element
                  <img
                    data-testid="camera-photo"
                    src={`${scene.base}/thumbs/${camPhoto}.jpg`}
                    alt={`What photo ${(selectedCamera ?? 0) + 1} saw`}
                    className="pointer-events-none absolute inset-0 h-full w-full object-contain opacity-60 transition-opacity duration-500 motion-reduce:transition-none [image-rendering:pixelated]"
                  />
                )}
              </div>

              {/* Photo mode: crossfades over the 3D view; the viewer underneath stays mounted. */}
              <div
                data-testid="photo-mode"
                data-open={photoCam ? "true" : "false"}
                aria-hidden={!photoCam}
                inert={!photoCam}
                className={cn(
                  "absolute inset-0 z-20 flex flex-col bg-ground transition-opacity duration-300 motion-reduce:transition-none",
                  photoCam ? "opacity-100" : "pointer-events-none opacity-0",
                )}
              >
                {photoCam && photoFrame && (
                  <>
                    <div className="flex flex-wrap items-center gap-2 p-3">
                      <button type="button" data-testid="photo-back" className="glass-btn glass rounded-full" onClick={() => setPhotoMode(null)}>
                        Back to 3D
                      </button>
                      <button
                        type="button"
                        data-testid="photo-stand"
                        className="glass-btn glass rounded-full"
                        onClick={() => {
                          setPhotoMode(null);
                          selectCamera(photoCam.view);
                        }}
                      >
                        Stand here in 3D
                      </button>
                      <span className="tabular ml-auto text-sm text-ink/80">Photo {photoCam.view + 1} of {cameras.length}</span>
                    </div>
                    <div className="grid min-h-0 flex-1 place-items-center px-3 pb-3">
                      <PhotoTile
                        base={scene.base}
                        frame={photoFrame}
                        cam={photoCam}
                        detections={detections.filter((d) => d.view === photoCam.view)}
                        highlightObject={highlightObject}
                        onSelectObject={selectObject}
                        onHoverObject={setHoverObject}
                        className="max-h-full w-auto max-w-full"
                        fit
                      />
                    </div>
                  </>
                )}
              </div>

              <div className={cn("pointer-events-none absolute inset-x-3 top-3 z-10 flex flex-wrap items-start justify-between gap-2", clearRail)}>
              <div className="glass pointer-events-auto flex items-center gap-0.5 rounded-2xl p-1 sm:flex-wrap" role="toolbar" aria-label="Viewer controls">
                <button type="button" className="glass-btn rounded-full" onClick={() => { setSelectedCamera(null); run("reset"); }}>Reset</button>
                <button type="button" className="glass-btn rounded-full" onClick={() => run("top")}>Top view</button>
                {narrow ? (
                  <div className="relative">
                    <button
                      type="button"
                      data-testid="toolbar-more"
                      className="glass-btn rounded-full"
                      aria-haspopup="true"
                      aria-expanded={moreOpen}
                      onClick={() => setMoreOpen((o) => !o)}
                    >
                      More
                    </button>
                    {moreOpen && (
                      <div role="menu" data-testid="toolbar-more-menu" className="glass absolute left-0 top-full z-30 mt-1 flex w-52 flex-col gap-0.5 rounded-2xl p-1">
                        {toolbarExtras}
                      </div>
                    )}
                  </div>
                ) : (
                  toolbarExtras
                )}
              </div>

              <div
                role="group"
                aria-label="What to show"
                data-testid="mode-toggle"
                data-mode={mode}
                className="glass pointer-events-auto flex gap-0.5 rounded-full p-1"
              >
                {(
                  [
                    ["sightings", "Every photo\u2019s detections"],
                    ["merged", "Counted once"],
                  ] as const
                ).map(([key, label]) => (
                  <button
                    key={key}
                    type="button"
                    data-testid={`mode-${key}`}
                    aria-pressed={mode === key}
                    onClick={() => chooseMode(key)}
                    className={cn("glass-btn relative rounded-full", mode === key && "!text-ground")}
                  >
                    {mode === key && (
                      <m.span aria-hidden layoutId="mode-pill" className="absolute inset-0 rounded-full bg-ink" transition={{ type: "spring", stiffness: 480, damping: 38 }} />
                    )}
                    <span className="relative">{label}</span>
                  </button>
                ))}
              </div>
              </div>

              {rays && selectedProof && photoMode === null && (
                <div
                  data-testid="stage-crop-dock"
                  className="glass pointer-events-auto absolute left-3 top-[4.25rem] z-10 hidden max-w-[calc(100%-26rem)] rounded-2xl p-2.5 lg:block"
                >
                  <p className="tabular px-0.5 text-[0.6875rem] text-ink-2">
                    <span className="text-ink">{objectLabel(selectedProof.id)}</span> · what each photo saw
                  </p>
                  <ul className="mt-2 flex gap-2">
                    {[
                      ...selectedProof.observations.map((o) => ({ det: o.det, view: o.view, tone: "kept" as const, note: o.errorPx === null ? "kept" : `${o.errorPx.toFixed(1)} px` })),
                      ...selectedProof.refusals.slice(0, 2).map((r) => ({ det: r.other, view: r.otherView, tone: "refused" as const, note: `refused ${r.reprojectionPx.toFixed(0)} px` })),
                    ].map((c) => {
                      const uv = uvById.get(c.det);
                      const cam = cameras.find((x) => x.view === c.view);
                      if (!uv || !cam) return null;
                      return (
                        <li key={`${c.tone}-${c.det}`} className="w-[5.5rem]">
                          <button
                            type="button"
                            onClick={() => selectCamera(c.view)}
                            aria-label={`Photo ${c.view + 1}, ${c.tone} sighting, ${c.note}. Stand where it was taken.`}
                            className={cn("block w-full overflow-hidden rounded-lg ring-1 transition-shadow", c.tone === "kept" ? "ring-emerald/50 hover:ring-emerald" : "ring-coral/45 hover:ring-coral")}
                          >
                            <PhotoCrop src={photoSrc(c.view)} uv={uv} width={cam.width} height={cam.height} tone={c.tone} />
                            <span className="flex justify-between gap-1 bg-surface-1 px-1.5 py-0.5 text-[0.625rem]">
                              <span className="tabular text-ink">P{String(c.view + 1).padStart(2, "0")}</span>
                              <span className={cn("tabular truncate", c.tone === "kept" ? "text-emerald" : "text-coral")}>{c.note}</span>
                            </span>
                          </button>
                        </li>
                      );
                    })}
                  </ul>
                </div>
              )}
              <Legend hasOutliers={outliers.size > 0} rays={rays && selectedProof !== null} ghost={ghost} compact={narrow} />
              {highlightObject !== null && outliers.has(highlightObject) && (
                <p
                  role="tooltip"
                  data-testid="depth-error-tip"
                  title={DEPTH_ERROR_TIP}
                  className={cn("glass pointer-events-none absolute right-3 top-16 z-10 max-w-60 rounded-xl px-3 py-2 text-sm", clearRail)}
                >
                  {DEPTH_ERROR_TIP}
                </p>
              )}
              <div className={cn("pointer-events-none absolute inset-x-3 bottom-3 z-10 flex justify-center", clearRail)}>
              {ids.length > CHIP_BAR_MAX ? (
                <ObjectNavigator ids={shownIds} selected={selectedObject} onSelect={selectObject} className="pointer-events-auto max-w-full" />
              ) : (
              <div role="group" aria-label="Counted objects" className="glass pointer-events-auto flex w-max max-w-full gap-1 overflow-x-auto rounded-full p-1">
                {scene.markers.markers.filter((marker) => shownIds.includes(marker.id)).map((marker) => (
                  <button
                    key={marker.id}
                    type="button"
                    data-testid={`object-${marker.id}`}
                    aria-pressed={selectedObject === marker.id}
                    aria-label={`Object ${objectLabel(marker.id)}`}
                    onClick={() => selectObject(selectedObject === marker.id ? null : marker.id)}
                    title={outliers.has(marker.id) ? DEPTH_ERROR_TIP : undefined}
                    onPointerEnter={() => setHoverObject(marker.id)}
                    onPointerLeave={() => setHoverObject(null)}
                    className={cn(
                      "h-8 min-w-8 shrink-0 rounded-full px-2.5 text-sm font-medium tabular-nums transition-colors",
                      highlightObject === marker.id ? "bg-accent text-accent-foreground" : "hover:bg-muted",
                    )}
                  >
                    {objectLabel(marker.id)}
                  </button>
                ))}
              </div>
              )}
              </div>
              {!railOpen && (
                <button
                  type="button"
                  data-testid="inspector-open"
                  onClick={() => setRailOpen(true)}
                  className="glass glass-btn absolute right-3 top-3 z-20 hidden rounded-full !px-3.5 !py-1.5 lg:inline-flex"
                >
                  Show inspector
                </button>
              )}
            </div>


          </section>

          <aside
            aria-label="Inspector"
            data-testid="inspector"
            data-open={railOpen}
            className={cn(
              "@container surface mt-4 flex flex-col divide-y divide-border overflow-hidden rounded-[22px] lg:bg-[rgb(11_16_27/0.8)] lg:backdrop-blur-xl lg:backdrop-saturate-150 lg:absolute lg:inset-y-3 lg:right-3 lg:z-20 lg:mt-0 lg:w-[23.25rem] lg:overflow-y-auto lg:overscroll-contain lg:rounded-2xl",
              !railOpen && "lg:hidden",
            )}
          >
            <div className="hidden items-center justify-between px-5 py-3 lg:flex">
              <p className="eyebrow">Inspector</p>
              <button type="button" data-testid="inspector-close" onClick={() => setRailOpen(false)} className="glass-btn rounded-full text-muted-foreground">
                Collapse
              </button>
            </div>
            <CountCard scene={scene} merge={merge} />
            {selectedProof && (
              <ProofDrawer
                proof={selectedProof}
                base={scene.base}
                frames={scene.manifest.frames}
                onSelect={(id) => {
                  restrict("all", nPhotos);
                  selectObject(id);
                }}
                onClose={() => setSelectedObject(null)}
                photoSrc={photoSrc}
                uvOf={(det) => uvById.get(det) ?? null}
                cameras={cameras}
              />
            )}

            <Workbench
              k={k}
              photos={nPhotos}
              onK={(n) => restrict(lens, n)}
              readout={countsAt(counts, proofs, k)}
              reruns={scene.reruns}
              autopsy={autopsy}
              lens={lens}
              onLens={(l) => restrict(l, k)}
              shown={shownIds.length}
              rays={rays}
              onRays={(on) => {
                setRays(on);
                if (selectedObject !== null) run("object", selectedObject);
              }}
              ghost={ghost}
              onGhost={toggleGhost}
              nextView={scene.nextView}
              onLookFromGhost={() => run("ghost")}
              noAngles={scene.result.instances.every((i) => i.tri_angle_deg == null)}
            />
          </aside>
        </div>
        <p className="-mt-1 px-1 text-sm text-muted-foreground">
          Drag to rotate, scroll to zoom. Pick a number to fly to that object, or a photo to open it with its boxes, then stand where it was taken.
        </p>

        <div aria-label="Photo strip" role="region" className="px-1 pt-2">
          <PhotosTab ctx={ctx} onOpen={setPhotoMode} openPhoto={photoMode} />
        </div>

        <section id="inspector" aria-labelledby="closer" className="surface min-w-0 rounded-[22px] p-5 sm:p-6">
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div>
              <h2 id="closer" className="font-display text-2xl font-semibold">
                Why each one was counted once
              </h2>
            </div>
            <div role="tablist" aria-label="Result details" className="flex gap-1 rounded-full border border-border bg-ground p-1">
              {TABS.map((t, i) => (
                <button
                  key={t}
                  role="tab"
                  id={`tab-${t}`}
                  type="button"
                  aria-selected={tab === t}
                  aria-controls={`panel-${t}`}
                  tabIndex={tab === t ? 0 : -1}
                  onClick={() => setTab(t)}
                  onKeyDown={(e) => {
                    const d = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
                    if (!d) return;
                    e.stopPropagation();
                    const next = TABS[(i + d + TABS.length) % TABS.length] ?? "Explain";
                    setTab(next);
                    document.getElementById(`tab-${next}`)?.focus();
                  }}
                  className={cn("relative whitespace-nowrap rounded-full px-4 py-1.5 text-sm font-medium", tab === t ? "text-foreground" : "text-muted-foreground")}
                >
                  {tab === t && (
                    <m.span aria-hidden layoutId="tab-indicator" className="absolute inset-0 rounded-full bg-surface-2 shadow-[inset_0_0_0_1px_var(--hairline-strong)]" transition={{ type: "spring", stiffness: 480, damping: 38 }} />
                  )}
                  <span className="relative">
                    {t}
                    {t === "Warnings" && scene.result.warnings.length > 0 && ` (${scene.result.warnings.length})`}
                  </span>
                </button>
              ))}
            </div>
          </div>
          <div role="tabpanel" id={`panel-${tab}`} aria-labelledby={`tab-${tab}`} tabIndex={0} className="mt-5">
            {tab === "Explain" && <ExplainTab ctx={ctx} />}
            {tab === "Warnings" && <WarningsTab scene={scene} />}
          </div>
        </section>

        <details className="rounded-[22px] border border-border bg-card p-5" data-testid="tech-details">
          <summary className="cursor-pointer text-sm font-semibold">Technical details</summary>
          <div className="mt-4">
            <TechnicalDetails scene={scene} />
          </div>
        </details>
      </div>
    </MotionProvider>
  );
}
