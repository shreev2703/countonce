import type { Metadata } from "next";
import type { ReactNode } from "react";

import { FruitNerfAttribution } from "@/components/attribution";
import { DarkIntro, PageShell } from "@/components/chrome/site-chrome";
import { ReplaySandbox } from "@/components/developers/replay-sandbox";
import { RepoLink } from "@/components/repo-link";
import { loadTraces } from "@/lib/developers/trace";

export const metadata: Metadata = {
  title: "For Developers · CountOnce",
  description:
    "Count objects from photos with the CountOnce API or the MCP server: quick start, limits and licences.",
};


const CURL = `export COUNTONCE_API_URL=https://YOUR-COUNTONCE-API-HOST
export COUNTONCE_API_KEY=co_live_REPLACE_ME

# 2 to 32 photos of one scene, base64-encoded
curl -sS -X POST "$COUNTONCE_API_URL/v1/jobs" \\
  -H "Authorization: Bearer $COUNTONCE_API_KEY" \\
  -H "Idempotency-Key: $(uuidgen)" \\
  -H "Content-Type: application/json" \\
  -d "{\\"prompt\\": \\"ripe red apples\\", \\"photos_b64\\": [\\"$(base64 -w0 a.jpg)\\", \\"$(base64 -w0 b.jpg)\\"]}"
# 202 -> {"id": "...", "status": "queued", "poll": "/v1/jobs/..."}

curl -sS "$COUNTONCE_API_URL/v1/jobs/JOB_ID" -H "Authorization: Bearer $COUNTONCE_API_KEY"`;

const PY = `import base64, os, time
import httpx

base = os.environ["COUNTONCE_API_URL"]
headers = {"Authorization": f"Bearer {os.environ['COUNTONCE_API_KEY']}"}
photos = [base64.b64encode(open(p, "rb").read()).decode() for p in ("a.jpg", "b.jpg")]

job = httpx.post(f"{base}/v1/jobs", headers=headers,
                 json={"prompt": "ripe red apples", "photos_b64": photos}).json()
while True:
    status = httpx.get(f"{base}/v1/jobs/{job['id']}", headers=headers).json()
    if status["status"] in ("done", "failed"):
        break
    time.sleep(3)
print(status["result"] or status["error_message"])  # count, interval, warnings`;

const MCP = `{
  "mcpServers": {
    "countonce": {
      "command": "countonce-mcp",
      "env": {
        "COUNTONCE_API_URL": "https://YOUR-COUNTONCE-API-HOST",
        "COUNTONCE_API_KEY": "co_live_REPLACE_ME"
      }
    }
  }
}`;

function Code({ label, children }: { label: string; children: string }) {
  return (
    <figure className="theme-film mt-3 overflow-hidden rounded-[6px] border border-border bg-ground">
      <figcaption className="flex items-center justify-between border-b border-border px-4 py-2">
        <span className="eyebrow !text-[0.6875rem]">{label}</span>
        <span aria-hidden className="flex gap-1.5">
          <span className="size-1.5 rounded-full bg-hairline-strong" />
          <span className="size-1.5 rounded-full bg-hairline-strong" />
        </span>
      </figcaption>
      <pre
        aria-label={label}
        tabIndex={0}
        className="overflow-x-auto p-4 font-mono text-[0.75rem] leading-relaxed text-ink/90"
      >
        <code>{children}</code>
      </pre>
    </figure>
  );
}

function Section({
  id,
  n,
  title,
  subtitle,
  children,
}: {
  id: string;
  n: number;
  title: string;
  /** One or two lines on what the block to the right does, so the rail reads on its own. */
  subtitle: string;
  children: ReactNode;
}) {
  return (
    <section
      className="row !py-12 lg:!grid-cols-[minmax(240px,32fr)_68fr] lg:!gap-x-12"
      aria-labelledby={id}
    >
      <div className="lg:sticky lg:top-24 lg:self-start">
        <p className="section-index !mb-3">{String(n).padStart(2, "0")}</p>
        <h2
          id={id}
          className="text-3xl font-semibold tracking-tight lg:text-4xl"
        >
          {title}
        </h2>
        <p className="mt-3 max-w-[30ch] text-[0.9375rem] leading-snug text-ink-2">
          {subtitle}
        </p>
      </div>
      <div className="min-w-0">{children}</div>
    </section>
  );
}

export default function Developers() {
  return (
    <PageShell bleed>
      <DarkIntro eyebrow="API · MCP · Replay" title="For Developers">
        Send a few photos of one scene and get back one count, with a range and
        warnings. The same service is available as a REST API and as an MCP tool
        for assistants such as Claude Desktop.
      </DarkIntro>
      <div className="bg-[var(--sheet)]">
        <div className="rows mx-auto max-w-[80rem] px-5 pb-24 sm:px-8">
          <p className="pb-10 pt-4 text-sm text-ink-2">
            This is a research project. Counts can be wrong; read the warnings
            and the research first.
          </p>
          <Section id="replay" n={1} title="Try it here"
            subtitle="Step through a recorded REST or MCP call, request by request, and watch the count come back.">
            <p className="text-sm text-muted-foreground">
              No server or key needed: this replays a prepared trace in your
              browser.
            </p>
            <ReplaySandbox traces={loadTraces()} />
            <FruitNerfAttribution className="mt-2" />
          </Section>

          <Section id="quickstart" n={2} title="API quick start"
            subtitle="Create a job, then poll it until it finishes. Copy-paste examples in curl and Python.">
            <p className="mt-2 text-sm text-muted-foreground">
              Authenticate with <code>Authorization: Bearer &lt;key&gt;</code>{" "}
              (or <code>X-API-Key</code>). Jobs are asynchronous: create one,
              then poll it. Send an <code>Idempotency-Key</code> so a retry
              never queues twice. Give a text <code>prompt</code>, an{" "}
              <code>exemplar</code>, or both.
            </p>
            <h3 className="mt-4 font-medium">curl</h3>
            <Code label="curl example">{CURL}</Code>
            <h3 className="mt-4 font-medium">Python</h3>
            <Code label="Python example">{PY}</Code>
            <p className="mt-3 text-sm text-muted-foreground">
              Longer captures can use sessions (<code>POST /v1/sessions</code>,
              then raw photo uploads, then finish). Full reference:{" "}
              <RepoLink inline className="link" path="docs/API.md">
                docs/API.md
              </RepoLink>{" "}
              and the{" "}
              <a className="link" href="/openapi.json">
                OpenAPI schema
              </a>
              .
            </p>
          </Section>

          <Section id="mcp" n={3} title="MCP setup"
            subtitle="Give Claude Desktop or Claude Code a count_objects tool in one config block.">
            <p className="mt-2 text-sm text-muted-foreground">
              Install with <code>pip install &apos;countonce[mcp]&apos;</code>,
              add this to your Claude Desktop config, restart, and the{" "}
              <code>count_objects</code> tool appears. For Claude Code run{" "}
              <code>
                claude mcp add countonce -e COUNTONCE_API_URL=... -e
                COUNTONCE_API_KEY=... -- countonce-mcp
              </code>
              . Keep the key in the config&apos;s <code>env</code> block, never
              in a chat.
            </p>
            <Code label="Claude Desktop config">{MCP}</Code>
            <p className="mt-3 text-sm text-muted-foreground">
              Details and troubleshooting:{" "}
              <RepoLink inline className="link" path="docs/MCP.md">
                docs/MCP.md
              </RepoLink>
              . Errors come back as typed results (<code>ok: false</code>,{" "}
              <code>error.code</code>, a tip), so the model can correct itself.
            </p>
          </Section>

          <Section id="limits" n={4} title="Limits"
            subtitle="Default caps per job and per key, and what the API returns when you reach one.">
            <table className="mt-3 w-full text-sm" data-testid="limits">
              <caption className="sr-only">Default API limits</caption>
              <thead>
                <tr className="text-left text-xs text-muted-foreground">
                  <th scope="col" className="py-2 pr-4 font-medium">
                    Limit
                  </th>
                  <th scope="col" className="font-medium">
                    Default
                  </th>
                </tr>
              </thead>
              <tbody>
                <tr className="border-t border-border">
                  <th
                    scope="row"
                    className="py-2.5 pr-4 text-left font-normal text-muted-foreground"
                  >
                    Photos per job
                  </th>
                  <td>2 to 32</td>
                </tr>
                <tr className="border-t border-border">
                  <th
                    scope="row"
                    className="py-2.5 pr-4 text-left font-normal text-muted-foreground"
                  >
                    Size per photo
                  </th>
                  <td>10 MiB (JPEG, PNG or WebP)</td>
                </tr>
                <tr className="border-t border-border">
                  <th
                    scope="row"
                    className="py-2.5 pr-4 text-left font-normal text-muted-foreground"
                  >
                    Requests per key
                  </th>
                  <td>
                    60 per minute (429 with <code>Retry-After</code>)
                  </td>
                </tr>
                <tr className="border-t border-border">
                  <th
                    scope="row"
                    className="py-2.5 pr-4 text-left font-normal text-muted-foreground"
                  >
                    Daily spend cap per key
                  </th>
                  <td>
                    5 USD of compute (429 <code>ERR_DAILY_SPEND_CAP</code>)
                  </td>
                </tr>
              </tbody>
            </table>
            <p className="mt-3 text-sm text-muted-foreground">
              A deployment can change these (<code>COUNTONCE_V1_*</code>). Live
              worker health and spend are on{" "}
              <a className="link" href="/status">
                /status
              </a>
              . Rejected jobs are never charged.
            </p>
          </Section>

          <Section id="pricing" n={5} title="Pricing"
            subtitle="What a job costs today, and why the caps exist.">
            <p
              className="mt-2 text-sm text-muted-foreground"
              data-testid="pricing"
            >
              <strong>Free, with caps.</strong> There is no charge and no paid
              tier. The limits above exist to keep the compute bill bounded, so
              a key that reaches its daily cap waits until the next UTC day.
              Per-job cost estimates shown by the API are placeholders until
              measured on real hardware.
            </p>
          </Section>

          <Section id="licences" n={6} title="Model licences"
            subtitle="Which weights the service runs, and what their licences allow.">
            <p
              className="mt-2 text-sm text-muted-foreground"
              data-testid="licences"
            >
              <strong>Non-commercial:</strong> the VGGT-1B weights are released
              under CC BY-NC 4.0, so the hosted API and its results are for
              research and non-commercial use only. GroundingDINO, OWLv2, DINOv2
              and SAM 2 are Apache-2.0 as far as checked. The full table,
              including unverified entries, is in{" "}
              <RepoLink inline className="link" path="docs/MODEL_CARD.md">
                docs/MODEL_CARD.md
              </RepoLink>
              ; see also{" "}
              <a className="link" href="/about#licences">
                About
              </a>
              .
            </p>
            <p className="mt-3 text-sm text-muted-foreground">
              Demo scenes use the FruitNeRF dataset (Meyer, Gilson, Schmid,
              Stamminger), CC BY 4.0.
            </p>
          </Section>
        </div>
      </div>
    </PageShell>
  );
}
