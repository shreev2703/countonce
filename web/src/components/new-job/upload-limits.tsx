import { uploadLimits } from "@/lib/upload/preflight";

/** "Before you start": the hard limits of a count, stated before anyone picks a file. */
export function UploadLimits({ video = true, inviteOnly = false }: { video?: boolean; inviteOnly?: boolean }) {
  return (
    <section aria-labelledby="upload-limits-title" className="rounded-lg border border-border bg-card p-4" data-testid="upload-limits">
      <h2 id="upload-limits-title" className="text-base font-semibold">
        Before you start
      </h2>
      <ul className="mt-2 list-disc space-y-1 pl-5 text-sm">
        {uploadLimits({ video, inviteOnly }).map((l) => (
          <li key={l.id} data-limit={l.id}>
            {l.text}
          </li>
        ))}
      </ul>
    </section>
  );
}
