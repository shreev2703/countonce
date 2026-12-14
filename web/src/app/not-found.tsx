import type { Metadata } from "next";
import Link from "next/link";

import { DarkIntro, PageShell } from "@/components/chrome/site-chrome";
import { TRY_DEMO } from "@/lib/site";

export const metadata: Metadata = {
  title: "Page not found · CountOnce",
  description: "This page does not exist. The demo, the research and the home page are one click away.",
  robots: { index: false },
};

/** The 404: one calm line in the dark opener, then the three places most people were heading. */
export default function NotFound() {
  return (
    <PageShell bleed>
      <DarkIntro eyebrow="404 · Not found" title="Nothing to count here.">
        This page does not exist, or it moved. Everything on the site is one click away.
      </DarkIntro>
      <div
        className="mx-auto max-w-[80rem] px-5 pb-24 pt-10 sm:px-8 sm:pt-12"
        // Inline: globals.css `.dark-intro + *` wins over utilities but reads --intro-fade, which is only set on .dark-intro.
        style={{ marginTop: "clamp(2.5rem, 8vh, 4.5rem)" }}
        data-testid="not-found"
      >
        <ul className="grid gap-4 sm:grid-cols-3">
          <li>
            <Link href={TRY_DEMO} className="stack-card block h-full" data-testid="not-found-demo">
              <p className="method-num">01</p>
              <p className="subhead">Demo</p>
              <p className="text-ink-2">Open a real reconstruction in 3D and check how each apple was counted once.</p>
            </Link>
          </li>
          <li>
            <Link href="/research" className="stack-card block h-full" data-testid="not-found-research">
              <p className="method-num">02</p>
              <p className="subhead">Research</p>
              <p className="text-ink-2">Every benchmark that has been run, failures included, and the current limits.</p>
            </Link>
          </li>
          <li>
            <Link href="/" className="stack-card block h-full" data-testid="not-found-home">
              <p className="method-num">03</p>
              <p className="subhead">Home</p>
              <p className="text-ink-2">Back to the start: what CountOnce does, in four steps.</p>
            </Link>
          </li>
        </ul>
      </div>
    </PageShell>
  );
}
