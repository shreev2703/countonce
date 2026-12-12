"use client";

import { useMemo, useState } from "react";

import { StatusBadge } from "@/components/ui/status-badge";
import type { DemoScene } from "@/lib/result-view/demo";
import {
  CHIP_BAR_MAX,
  explainPair,
  intervalText,
  objectLabel,
  type CameraPose,
  type Detection,
  type Status,
} from "@/lib/result-view/model";
import { plainWarning } from "@/lib/result-view/plain";
import { cn } from "@/lib/utils";

import { ObjectNavigator } from "./object-navigator";
import { PhotoTile } from "./photo-tile";

export interface PanelCtx {
  scene: DemoScene;
  cameras: CameraPose[];
  detections: Detection[];
  selectedObject: number | null;
  highlightObject: number | null;
  onSelectObject: (id: number | null) => void;
  onHoverObject: (id: number | null) => void;
}

/**
 * The photos, with every detection drawn on them. Boxes select objects; the caption button stands
 * the 3D camera where the photo was taken (when `onFly` is given).
 */
/** Strips longer than this scroll sideways instead of wrapping into a grid. */
export const STRIP_SCROLL_MIN = 8;

export function PhotosTab({
  ctx,
  onOpen,
  openPhoto = null,
}: {
  ctx: PanelCtx;
  /** Opens (or, for the already open photo, closes) full-photo mode. */
  onOpen?: (view: number | null) => void;
  openPhoto?: number | null;
}) {
  const [filter, setFilter] = useState<Status | "all">("all");
  const filters: [Status | "all", string][] = [
    ["all", "All"],
    ["new", "Counted here"],
    ["duplicate", "Seen again"],
    ["rejected", "Discarded"],
  ];
  const scrolls = ctx.cameras.length > STRIP_SCROLL_MIN;
  return (
    <div>
      <div role="group" aria-label="Filter detections by status" className="mb-3 flex flex-wrap gap-1.5">
        {filters.map(([f, label]) => (
          <button
            key={f}
            type="button"
            aria-pressed={filter === f}
            onClick={() => setFilter(f)}
            className={cn(
              "rounded-full border border-border bg-white px-3 py-1 text-sm transition-colors hover:border-foreground/30",
              filter === f && "border-transparent bg-ink text-white hover:border-transparent",
            )}
          >
            {label}
          </button>
        ))}
      </div>
      <ul
        aria-label="Photos"
        data-testid="photo-strip"
        data-scrolling={scrolls}
        className={cn(
          scrolls
            ? "-mx-1 flex snap-x gap-3 overflow-x-auto px-1 pb-3"
            : "grid grid-cols-2 gap-3 sm:grid-cols-3 md:grid-cols-5",
        )}
      >
        {ctx.cameras.map((cam) => {
          const frame = ctx.scene.manifest.frames[cam.view] ?? "";
          const dets = ctx.detections.filter((d) => d.view === cam.view && (filter === "all" || d.status === filter));
          const all = ctx.detections.filter((d) => d.view === cam.view && d.status !== "rejected");
          const fresh = all.filter((d) => d.status === "new").length;
          const here = openPhoto === cam.view;
          const marker = ctx.scene.comparison?.marker_photos?.includes(cam.view) ? " · calibration marker" : "";
          const caption = `Photo ${cam.view + 1} · ${all.length} found · ${fresh} new${marker}`;
          return (
            <li key={cam.view} data-testid={`photo-${cam.view}`} className={cn(scrolls && "w-40 shrink-0 snap-start sm:w-44")}>
              <PhotoTile
                base={ctx.scene.base}
                frame={frame}
                cam={cam}
                detections={dets}
                highlightObject={ctx.highlightObject}
                onSelectObject={ctx.onSelectObject}
                onHoverObject={ctx.onHoverObject}
                className={cn("rounded-xl", here && "ring-2 ring-cobalt ring-offset-2 ring-offset-background")}
              />
              {onOpen ? (
                <button
                  type="button"
                  data-testid={`strip-${cam.view}`}
                  aria-pressed={here}
                  aria-label={`Open photo ${cam.view + 1}`}
                  onClick={() => onOpen(here ? null : cam.view)}
                  className={cn(
                    "mt-1.5 block min-h-6 w-full truncate rounded-md px-1 py-0.5 text-left text-xs",
                    here ? "bg-cobalt/10 font-semibold text-cobalt" : "font-medium",
                  )}
                >
                  {caption}
                </button>
              ) : (
                <p className="mt-1 truncate text-sm text-muted-foreground">{caption}</p>
              )}
            </li>
          );
        })}
      </ul>
    </div>
  );
}

const fmt = (v: number | null, d = 2) => (v === null ? "n/a" : v.toFixed(d));

export function ExplainTab({ ctx }: { ctx: PanelCtx }) {
  const { scene, detections, selectedObject } = ctx;
  const members = useMemo(
    () => detections.filter((d) => selectedObject !== null && d.objectId === selectedObject),
    [detections, selectedObject],
  );
  const [pair, setPair] = useState<{ a: string; b: string } | null>(null);
  const a = detections.find((d) => d.id === (pair?.a ?? members[0]?.id));
  const b = detections.find((d) => d.id === (pair?.b ?? members[1]?.id));
  const exp = a && b && a.id !== b.id ? explainPair(scene.result, a, b) : null;
  const options = detections.map((d) => (
    <option key={d.id} value={d.id}>
      Photo {d.view + 1} · {d.objectId === null ? "discarded" : `object ${objectLabel(d.objectId)}`} · {d.id}
    </option>
  ));
  return (
    <div className="space-y-4">
      <p className="text-sm text-muted-foreground">
        Pick an object to see where it appears, or compare any two sightings to see why they were (or were not)
        counted as one.
      </p>
      {scene.result.instances.length > CHIP_BAR_MAX ? (
        <ObjectNavigator
          ids={scene.result.instances.map((i) => i.id)}
          selected={selectedObject}
          testId="explain-nav"
          className="w-fit"
          onSelect={(id) => {
            ctx.onSelectObject(id);
            setPair(null);
          }}
        />
      ) : (
        <div role="group" aria-label="Objects" className="flex flex-wrap gap-2">
          {scene.result.instances.map((i) => (
            <button
              key={i.id}
              type="button"
              aria-pressed={selectedObject === i.id}
              onClick={() => {
                ctx.onSelectObject(i.id);
                setPair(null);
              }}
              className={cn("rounded-full border border-border px-3 py-1 text-sm", selectedObject === i.id && "bg-accent text-accent-foreground")}
            >
              {objectLabel(i.id)}
            </button>
          ))}
        </div>
      )}
      {selectedObject !== null && (
        <section aria-label={`Members of ${objectLabel(selectedObject)}`}>
          <h3 className="text-sm font-semibold">
            Object {objectLabel(selectedObject)} was seen {members.length} times
          </h3>
          <ul className="mt-1 text-sm">
            {members.map((d) => (
              <li key={d.id} className="flex items-center gap-2 py-0.5">
                <span className="tabular-nums">Photo {d.view + 1}</span>
                <StatusBadge status={d.status} />
              </li>
            ))}
          </ul>
        </section>
      )}
      <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
        <label className="text-sm">
          First sighting to compare
          <select
            className="mt-1 block w-full rounded border border-border bg-card p-2"
            value={a?.id ?? ""}
            onChange={(e) => setPair({ a: e.target.value, b: b?.id ?? "" })}
          >
            <option value="">Choose…</option>
            {options}
          </select>
        </label>
        <label className="text-sm">
          Second sighting to compare
          <select
            className="mt-1 block w-full rounded border border-border bg-card p-2"
            value={b?.id ?? ""}
            onChange={(e) => setPair({ a: a?.id ?? "", b: e.target.value })}
          >
            <option value="">Choose…</option>
            {options}
          </select>
        </label>
      </div>
      {exp ? (
        <section aria-label="Match explanation" data-testid="explanation" className="rounded-lg border border-border p-3">
          <p className="font-medium">{exp.sentence}</p>
          <details className="mt-2 text-sm">
            <summary className="cursor-pointer text-muted-foreground">Measurements behind this</summary>
            <dl className="mt-2 grid grid-cols-2 gap-x-4 gap-y-1 tabular-nums">
              <dt>Distance apart in 3D</dt>
              <dd>{exp.distanceInSizes === null ? "n/a" : `${fmt(exp.distanceInSizes)} object sizes`}</dd>
              <dt>Position mismatch in the photo</dt>
              <dd>{exp.reprojectionPx === null ? "n/a" : `${fmt(exp.reprojectionPx)} px`}</dd>
              <dt>Look-alike score</dt>
              <dd>{fmt(exp.appearance)}</dd>
              <dt>Match probability</dt>
              <dd>{fmt(exp.matchProb)}</dd>
              <dt>Decision</dt>
              <dd>{exp.decision === "same" ? "Same object" : "Different objects"}</dd>
              <dt>Rule</dt>
              <dd>{exp.rule}</dd>
            </dl>
          </details>
        </section>
      ) : (
        <p className="text-sm text-muted-foreground">Choose two different sightings.</p>
      )}
    </div>
  );
}

export function WarningsTab({ scene }: { scene: DemoScene }) {
  const { warnings } = scene.result;
  if (!warnings.length) return <p className="text-sm text-muted-foreground">No warnings for this scene.</p>;
  return (
    <ul className="space-y-3">
      {warnings.map((w) => (
        <li key={w.code} className="rounded-md border border-border p-3" data-testid="warning">
          <p className="font-medium">{plainWarning(w, scene.result)}</p>
          {w.fix && (
            <p className="mt-1 text-sm text-muted-foreground">
              <span className="font-semibold">How to fix: </span>
              {w.fix}
            </p>
          )}
        </li>
      ))}
    </ul>
  );
}

export function TechnicalDetails({ scene }: { scene: DemoScene }) {
  const { result, manifest, provenance } = scene;
  const rows: [string, string][] = [
    ["Detector", result.model_versions.detector],
    ["Backbone", result.model_versions.backbone],
    ["Associator", result.model_versions.associator],
    ["Interval (raw)", intervalText(result)],
    ["Schema version", result.schema_version],
    ["Recon cache hit", result.recon_cache_hit ? "yes" : "no"],
    ["Peak VRAM", `${result.peak_vram_mb.toFixed(0)} MB`],
    ["Commit", provenance.commit.slice(0, 10)],
    ["Run at (UTC)", provenance.timestamp],
    ["Photos", String(manifest.frames.length)],
    ["3D points", `${manifest.n_points}`],
  ];
  return (
    <div className="space-y-4">
      <dl className="grid grid-cols-2 gap-x-4 gap-y-1 text-sm">
        {rows.map(([k, v]) => (
          <div key={k} className="contents">
            <dt className="text-muted-foreground">{k}</dt>
            <dd className="break-all tabular-nums">{v}</dd>
          </div>
        ))}
      </dl>
      <section aria-label="Timings per stage">
        <h3 className="text-sm font-semibold">Timings per stage</h3>
        <ul className="mt-1 text-sm tabular-nums">
          {Object.entries(result.timings).map(([k, v]) => (
            <li key={k}>
              {k}: {v.toFixed(3)} s
            </li>
          ))}
        </ul>
      </section>
      {result.warnings.length > 0 && (
        <section aria-label="Raw warnings">
          <h3 className="text-sm font-semibold">Warnings as recorded</h3>
          <ul className="mt-1 text-sm">
            {result.warnings.map((w) => (
              <li key={w.code}>
                <code>{w.code}</code>: {w.message}
              </li>
            ))}
          </ul>
        </section>
      )}
      <a className="text-sm font-medium text-accent underline" href={`${scene.base}/result.json`}>
        Raw result.json
      </a>
    </div>
  );
}
