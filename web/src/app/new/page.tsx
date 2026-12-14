import { PageShell } from "@/components/chrome/site-chrome";
import { NewJobForm } from "@/components/new-job/new-job-form";
import { ShowcaseMode } from "@/components/status/showcase-mode";
import { countingAvailable } from "@/lib/counting-available";
import { requireSession } from "@/lib/server/require-session";

export const metadata = {
  title: "New count · CountOnce",
  description: "Upload 3 to 20 photos of a still scene and CountOnce counts each object once.",
  robots: { index: false },
};
export const dynamic = "force-dynamic";

export default async function NewPage() {
  if (!countingAvailable()) {
    return (
      <PageShell>
        <div className="mx-auto max-w-3xl px-4 py-8">
          <p className="section-index">New count</p>
          <ShowcaseMode reason="not_configured" headingLevel={1} className="!mt-3" testId="new-showcase" />
        </div>
      </PageShell>
    );
  }
  await requireSession("/new");
  return (
    <PageShell>
      <div className="mx-auto flex max-w-3xl flex-col gap-4 px-4 py-8">
        <h1 className="display-lg">New count</h1>
        <NewJobForm />
      </div>
    </PageShell>
  );
}
