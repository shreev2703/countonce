"use client";

import { useEffect, useRef, useState } from "react";

import type { DemoScene } from "@/lib/result-view/demo";
import type { CameraPose } from "@/lib/result-view/model";
import { cocoJson, objectsCsv, pythonReproducer, type Autopsy, type ObjectProof } from "@/lib/result-view/proof";

function download(name: string, type: string, text: string) {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
  // The browser starts the download asynchronously; revoking in the same tick can cancel it on a busy main thread.
  setTimeout(() => URL.revokeObjectURL(url), 10_000);
}

/** COCO JSON, per-object CSV, a Python reproducer and the current deep link. */
export function ExportMenu({
  scene,
  cameras,
  proofs,
  autopsy,
}: {
  scene: DemoScene;
  cameras: CameraPose[];
  proofs: Map<number, ObjectProof>;
  autopsy: Autopsy;
}) {
  const [open, setOpen] = useState(false);
  const [code, setCode] = useState<string | null>(null);
  const [status, setStatus] = useState("");
  const root = useRef<HTMLDivElement>(null);
  const id = scene.manifest.scene_id;

  useEffect(() => {
    if (!open) return;
    const close = (e: PointerEvent | KeyboardEvent) => {
      if (e instanceof KeyboardEvent ? e.key === "Escape" : !root.current?.contains(e.target as Node)) setOpen(false);
    };
    document.addEventListener("pointerdown", close);
    document.addEventListener("keydown", close);
    return () => {
      document.removeEventListener("pointerdown", close);
      document.removeEventListener("keydown", close);
    };
  }, [open]);

  const copy = async (text: string, done: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setStatus(done);
    } catch {
      setStatus("Copy is blocked in this browser; select the text instead.");
    }
  };

  const item = "w-full rounded-xl px-3 py-2 text-left text-sm font-medium hover:bg-muted";
  return (
    <div ref={root} className="sm:relative">
      <button
        type="button"
        data-testid="export-button"
        aria-expanded={open}
        aria-haspopup="true"
        onClick={() => setOpen((o) => !o)}
        className="btn btn-primary btn-sm"
      >
        Export
      </button>
      {open && (
        <div data-testid="export-menu" className="surface absolute inset-x-0 z-30 mt-2 rounded-2xl p-2 sm:left-auto sm:w-[32rem]">
          <button type="button" data-testid="export-coco" className={item} onClick={() => download(`${id}-coco.json`, "application/json", cocoJson(id, scene.result, cameras, scene.manifest.frames))}>
            COCO JSON
            <span className="block text-xs font-normal text-muted-foreground">One box per kept sighting, sized from its 3D size</span>
          </button>
          <button type="button" data-testid="export-csv" className={item} onClick={() => download(`${id}-objects.csv`, "text/csv", objectsCsv(proofs, scene.result, autopsy))}>
            Per-object CSV
            <span className="block text-xs font-normal text-muted-foreground">Position, views, confidence, reprojection error, lenses</span>
          </button>
          <button
            type="button"
            data-testid="export-python"
            className={item}
            onClick={() => {
              const text = pythonReproducer(window.location.origin, id, scene.result.count);
              setCode(text);
              void copy(text, "Python copied.");
            }}
          >
            Copy Python reproducer
            <span className="block text-xs font-normal text-muted-foreground">Re-checks the count and errors from result.json</span>
          </button>
          <button type="button" data-testid="export-link" className={item} onClick={() => void copy(window.location.href, "Link to this view copied.")}>
            Copy link to this view
          </button>
          <p role="status" className="px-3 pt-1 text-xs text-muted-foreground" data-testid="export-status">
            {status}
          </p>
          {code && (
            <pre tabIndex={0} aria-label="Python reproducer" data-testid="python-code" className="mt-1 max-h-60 overflow-auto rounded-xl bg-muted p-3 text-xs">
              <code>{code}</code>
            </pre>
          )}
        </div>
      )}
    </div>
  );
}
