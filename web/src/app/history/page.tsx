import { PageShell } from "@/components/chrome/site-chrome";
import { HistoryList } from "@/components/job/history-list";
import { LocalHistoryList } from "@/components/job/local-history-list";
import { countingAvailable } from "@/lib/counting-available";
import { requireSession } from "@/lib/server/require-session";
import { workerUrl } from "@/lib/worker/client";

export const metadata = {
  title: "History · CountOnce",
  description: "Your past counts on this CountOnce deployment.",
  robots: { index: false },
};
export const dynamic = "force-dynamic";

export default async function HistoryPage() {
  const session = await requireSession("/history");
  // Server-side history needs the queue API and an account on it. A worker-only deployment counts
  // straight from the browser and keeps nothing on the server, so its history lives in the browser.
  const serverHistory = workerUrl() === null && countingAvailable() && Boolean(session.apiKey);
  return (
    <PageShell>
      <div className="mx-auto max-w-3xl px-4 py-8">
        <h1 className="display-lg mb-6">History</h1>
        {serverHistory ? <HistoryList /> : <LocalHistoryList canCount={countingAvailable()} />}
      </div>
    </PageShell>
  );
}
