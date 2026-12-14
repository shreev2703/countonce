import Link from "next/link";
import type { ReactNode } from "react";

const REPO = "https://github.com/shreev2703/countonce/blob/main";

/**
 * What the site says when no GPU backend can take new photos: either none is configured at build
 * time (the public gallery deployment) or one is configured but not answering. Everything that
 * replays recorded runs keeps working, so this is a mode, not an error, and it says how to attach a
 * worker. Hook-free, so both server pages and the client status poller can render it.
 */
export function ShowcaseMode({
  reason,
  headingLevel = 2,
  className,
  testId = "showcase-mode",
}: {
  reason: "not_configured" | "unreachable";
  headingLevel?: 1 | 2;
  className?: string;
  testId?: string;
}) {
  const Heading = headingLevel === 1 ? "h1" : "h2";
  const Sub = headingLevel === 1 ? "h2" : "h3";
  return (
    <section
      aria-labelledby={`${testId}-title`}
      data-testid={testId}
      data-reason={reason}
      className={["mt-6 rounded-lg border border-border bg-card p-6 shadow-sm sm:p-8", className].filter(Boolean).join(" ")}
    >
      <p className="eyebrow flex items-center gap-2">
        <span aria-hidden className="size-2 rounded-full bg-emerald" />
        Showcase mode · local replay
      </p>
      <Heading id={`${testId}-title`} className={headingLevel === 1 ? "display-lg mt-2" : "mt-2 text-2xl font-semibold"}>
        {reason === "unreachable" ? "The GPU backend is not answering" : "No GPU worker is attached"}
      </Heading>
      <p className="mt-3 text-muted-foreground">
        {reason === "unreachable"
          ? "A backend is configured but did not respond. It may be scaled to zero or switched off. Until it answers, new counts cannot start."
          : "This deployment runs as a showcase, so new counts cannot start and no photo you choose is sent anywhere."}{" "}
        The demo scenes, the 3D workbench and the developer sandbox replay recorded runs in your browser and work as
        usual.
      </p>
      {reason === "unreachable" && (
        <p role="status" className="caption mt-2">
          This page checks again every 30 seconds.
        </p>
      )}

      <Sub className="mt-6 font-semibold">Attach a GPU worker</Sub>
      <div className="mt-3 grid gap-4 md:grid-cols-2">
        <Option
          title="Serverless, on Modal"
          note="Scales to zero when idle."
          code={"pip install modal && modal setup\nmodal deploy deploy/modal_worker.py"}
          after={
            <>
              Set <code>NEXT_PUBLIC_WORKER_URL</code> to the URL it prints and rebuild the site.{" "}
              <a className="link" href={`${REPO}/deploy/MODAL_DEPLOY.md`}>
                Modal guide
              </a>
            </>
          }
        />
        <Option
          title="Self-hosted, with Docker"
          note="On your own NVIDIA GPU."
          code={
            'docker build -t countonce-worker \\\n  -f docker/worker.Dockerfile .\ndocker run --gpus all \\\n  -v "$PWD/weights:/weights:ro" \\\n  -v "$PWD/data:/data" countonce-worker'
          }
          after={
            <>
              Run the API next to it, then build the site with <code>NEXT_PUBLIC_UPLOADS_ENABLED=1</code> and{" "}
              <code>COUNTONCE_API_URL</code> set to that API.{" "}
              <a className="link" href={`${REPO}/docs/DEPLOY.md`}>
                Deploy guide
              </a>
            </>
          }
        />
      </div>

      <p className="mt-6 flex flex-wrap gap-3">
        <Link href="/demo/fruitnerf-tree-01" className="btn btn-primary btn-sm">
          Open the 3D workbench
        </Link>
        <Link href="/demo" className="btn btn-secondary btn-sm">
          Demo scenes
        </Link>
        <Link href="/developers" className="btn btn-secondary btn-sm">
          Developer sandbox
        </Link>
      </p>
    </section>
  );
}

function Option({ title, note, code, after }: { title: string; note: string; code: string; after: ReactNode }) {
  return (
    <div className="min-w-0 rounded-md border border-border p-4">
      <p className="font-medium">{title}</p>
      <p className="caption">{note}</p>
      <pre
        aria-label={`${title}: commands`}
        tabIndex={0}
        className="theme-film mt-3 overflow-x-auto rounded-[6px] border border-border bg-ground p-3 font-mono text-[0.75rem] leading-relaxed text-ink/90"
      >
        <code>{code}</code>
      </pre>
      <p className="mt-3 text-sm text-muted-foreground">{after}</p>
    </div>
  );
}
