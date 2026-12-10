import Link from "next/link";

import { PageShell } from "@/components/chrome/site-chrome";
import { NewJobForm } from "@/components/new-job/new-job-form";
import { countingAvailable } from "@/lib/counting-available";
import { requireSession } from "@/lib/server/require-session";

export const metadata = { title: "New count · CountOnce" };
export const dynamic = "force-dynamic";

export default async function NewPage() {
  if (!countingAvailable()) {
    return (
      <PageShell>
        <div className="mx-auto flex max-w-3xl flex-col gap-4 px-4 py-8" data-testid="new-coming-soon">
          <h1 className="text-2xl font-semibold">New count: coming soon</h1>
          <p className="text-muted-foreground">
            Counting your own photos needs a GPU worker, and none is deployed yet. Nothing you upload here would be
            processed. Meanwhile, browse the recorded demo scenes and the research results.
          </p>
          <p className="flex gap-4 text-sm font-medium text-cobalt">
            <Link href="/demo" className="underline-offset-4 hover:underline">Demo scenes</Link>
            <Link href="/research" className="underline-offset-4 hover:underline">Research</Link>
          </p>
        </div>
      </PageShell>
    );
  }
  await requireSession("/new");
  return (
    <PageShell>
      <div className="mx-auto flex max-w-3xl flex-col gap-4 px-4 py-8">
        <h1 className="text-2xl font-semibold">New count</h1>
        <NewJobForm />
      </div>
    </PageShell>
  );
}
