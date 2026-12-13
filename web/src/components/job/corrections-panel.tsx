"use client";

import { useState } from "react";

import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { api, type CorrectionAction } from "@/lib/api/browser";
import { buildCameras, buildDetections, objectLabel } from "@/lib/result-view/model";
import type { Result } from "@/lib/schemas/result";

import { PhotoTaps, parseTap, tapId } from "./photo-taps";

/**
 * Corrections on the stored result: "not an object" (reject), "same object" (merge two
 * instances) and "different objects" (split some views off one). The server replays them on the
 * original result, so nothing is lost and repeating one does nothing.
 */
export function CorrectionsPanel({
  jobId,
  result,
  saved = [],
  onChanged,
}: {
  jobId: string;
  result: Result;
  /** Corrections already stored, to draw the user's own "missed one" taps. */
  saved?: { action: string; detection_ids: string[] }[];
  onChanged: () => void;
}) {
  const [picked, setPicked] = useState<number[]>([]);
  const [splitting, setSplitting] = useState<number | null>(null);
  const [members, setMembers] = useState<string[]>([]);
  const [consent, setConsent] = useState(false);
  const [msg, setMsg] = useState<{ ok: boolean; text: string } | null>(null);
  const [busy, setBusy] = useState(false);

  const run = async (action: CorrectionAction, detection_ids: string[]) => {
    setBusy(true);
    try {
      const r = await api.correct(jobId, { action, detection_ids, consent });
      setMsg({ ok: true, text: r.idempotent_replay ? "Already applied." : `Done. The count is now ${r.corrected_count} (model count ${r.model_count}).` });
      setPicked([]);
      setSplitting(null);
      setMembers([]);
      onChanged();
    } catch (e) {
      setMsg({ ok: false, text: (e as Error).message });
    } finally {
      setBusy(false);
    }
  };

  const byId = new Map(result.instances.map((i) => [i.id, i]));
  const cams = buildCameras(result);
  const dets = buildDetections(result);
  const owner = new Map(result.instances.flatMap((i) => i.members.map((m) => [m, i.id] as const)));
  const taps = saved.filter((c) => c.action === "add").flatMap((c) => c.detection_ids.map(parseTap).filter((t) => t !== null));
  const mergeIds = picked.map((id) => byId.get(id)?.members[0]).filter((m): m is string => Boolean(m));

  return (
    <Card aria-label="Corrections" data-testid="corrections">
      <h3 className="font-semibold">Something wrong? Correct it</h3>
      <p className="text-sm text-muted-foreground">Tap an object that is not one, or tap empty space where the count missed one. Your original result is kept.</p>
      {cams.length > 0 && (
        <div className="mt-3 grid gap-3 sm:grid-cols-2" data-testid="tap-photos">
          {cams.map((cam) => (
            <PhotoTaps
              key={cam.view}
              cam={cam}
              detections={dets.filter((d) => d.view === cam.view)}
              objectOf={(id) => owner.get(id) ?? null}
              added={taps.filter((t) => t.view === cam.view)}
              busy={busy}
              onNotOne={(obj) => void run("reject", byId.get(obj)?.members ?? [])}
              onMissedOne={(u, v) => void run("add", [tapId(cam.view, u, v)])}
            />
          ))}
        </div>
      )}
      <ul className="mt-3 flex flex-col gap-2">
        {result.instances.map((i) => (
          <li key={i.id} data-testid={`instance-${i.id}`} className="flex flex-wrap items-center gap-2 rounded-md border border-border p-2 text-sm">
            <label className="flex items-center gap-2">
              <input type="checkbox" checked={picked.includes(i.id)} onChange={(e) => setPicked((p) => (e.target.checked ? [...p, i.id] : p.filter((x) => x !== i.id)))} />
              <span className="font-medium">{objectLabel(i.id)}</span>
              <span className="text-muted-foreground">seen in {i.n_views} photo{i.n_views === 1 ? "" : "s"}</span>
            </label>
            <span className="ml-auto flex gap-2">
              <Button type="button" size="sm" variant="outline" disabled={busy} onClick={() => void run("reject", i.members)}>
                Not one
              </Button>
              {i.members.length > 1 && (
                <Button type="button" size="sm" variant="outline" onClick={() => { setSplitting(splitting === i.id ? null : i.id); setMembers([]); }}>
                  Split…
                </Button>
              )}
            </span>
            {splitting === i.id && (
              <fieldset className="basis-full">
                <legend className="text-xs text-muted-foreground">Tick the photos that show a different object</legend>
                {i.members.map((m) => (
                  <label key={m} className="mr-3 inline-flex items-center gap-1">
                    <input type="checkbox" checked={members.includes(m)} onChange={(e) => setMembers((cur) => (e.target.checked ? [...cur, m] : cur.filter((x) => x !== m)))} />
                    photo {Number(m.split(":")[0]) + 1}
                  </label>
                ))}
                <Button type="button" size="sm" disabled={busy || members.length === 0 || members.length >= i.members.length} onClick={() => void run("split", members)}>
                  Split off
                </Button>
              </fieldset>
            )}
          </li>
        ))}
      </ul>
      <div className="mt-3 flex flex-col gap-2">
        <Button type="button" variant="outline" className="self-start" disabled={busy || picked.length < 2} onClick={() => void run("merge", mergeIds)}>
          Merge {picked.length || ""} selected (same object)
        </Button>
        <Button type="button" variant="outline" className="self-start" onClick={() => void downloadCoco(jobId)}>
          Download my corrections (COCO JSON)
        </Button>
        <label className="flex items-center gap-2 text-sm">
          <input type="checkbox" checked={consent} onChange={(e) => setConsent(e.target.checked)} />
          Let CountOnce use my corrections to improve (optional). Only corrections made while this is ticked are saved for training and included in the COCO file.
        </label>
      </div>
      {msg && (
        <p role={msg.ok ? "status" : "alert"} data-testid="correction-msg" className="mt-2 text-sm">
          {msg.text}
        </p>
      )}
    </Card>
  );
}

async function downloadCoco(jobId: string) {
  const coco = await api.correctionsCoco(jobId);
  const url = URL.createObjectURL(new Blob([JSON.stringify(coco, null, 2)], { type: "application/json" }));
  const a = document.createElement("a");
  a.href = url;
  a.download = `corrections-${jobId.slice(0, 8)}.coco.json`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 10_000);
}
