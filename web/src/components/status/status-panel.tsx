"use client";

import { useQuery } from "@tanstack/react-query";

import { Card } from "@/components/ui/card";
import { api, isOffline } from "@/lib/api/browser";

import { ShowcaseMode } from "./showcase-mode";

const seconds = (s: number | null) => (s === null ? "unknown" : s < 90 ? `${Math.round(s)} s` : `${(s / 60).toFixed(1)} min`);
const OUTCOME: Record<string, string> = { done: "Finished", failed: "Failed", dead_letter: "Failed after retries" };

/** How often to look again while the backend is down: slower than the live refresh, so a cold or
 * switched-off backend is not hammered and the console is not flooded. */
const DOWN_RETRY_MS = 30_000;

export function StatusPanel() {
  const q = useQuery({
    queryKey: ["status"],
    queryFn: api.status,
    refetchInterval: (query) =>
      query.state.status === "error" || (query.state.data && isOffline(query.state.data)) ? DOWN_RETRY_MS : 10_000,
    retry: false,
  });
  if (q.isPending) return <p className="mt-6 text-muted-foreground">Checking…</p>;
  // Offline is a state, not an error: the BFF reports an unreachable API as `{ offline: true }`.
  if (q.isError || isOffline(q.data)) return <ShowcaseMode reason="unreachable" testId="status-down" />;
  const s = q.data;
  const stats = [
    ["Worker", s.workers_online > 0 ? "Online" : "Offline"],
    ["Jobs waiting", String(s.queue.queued)],
    ["Jobs running", String(s.queue.running)],
  ];
  return (
    <div data-testid="status-panel">
      {s.workers_online === 0 && (
        <p className="mt-6 rounded-lg border border-border bg-card p-4 text-sm" data-testid="status-no-worker">
          <span className="font-medium">Counting is offline right now.</span>{" "}
          <span className="text-muted-foreground">
            New uploads wait in the queue and start when a worker is back. The demos and benchmark work.
          </span>
        </p>
      )}
      <ul className="mt-6 grid gap-4 sm:grid-cols-3">
        {stats.map(([label, value]) => (
          <li key={label}>
            <Card>
              <p className="text-sm text-muted-foreground">{label}</p>
              <p className="tabular text-3xl font-semibold">{value}</p>
            </Card>
          </li>
        ))}
      </ul>
      {(s.alerts ?? []).map((a) => (
        <p key={a.code} role="alert" data-testid={`alert-${a.code}`} className="mt-4 rounded border border-border p-3 text-sm font-medium">
          {a.message}
        </p>
      ))}
      {s.spend && (
        <p className="tabular mt-4 text-sm text-muted-foreground" data-testid="status-spend">
          Spend today: ${s.spend.spent_usd.toFixed(2)}
          {s.spend.cap_usd !== null ? ` of $${s.spend.cap_usd.toFixed(2)} (${Math.round((s.spend.fraction ?? 0) * 100)}%)` : " (no service-wide cap)"}
        </p>
      )}
      {s.processing_paused && (
        <p role="status" className="mt-4 text-sm">
          Processing is paused. Submitted jobs stay queued and start when the worker comes back.
        </p>
      )}
      <h2 className="mt-8 text-xl font-semibold">Recent jobs</h2>
      {s.recent.length === 0 ? (
        <p className="mt-2 text-muted-foreground">No finished jobs yet.</p>
      ) : (
        <table className="tabular mt-2 w-full text-sm">
          <thead>
            <tr className="border-b border-border text-left">
              <th scope="col" className="py-2">Finished</th>
              <th scope="col" className="py-2">Outcome</th>
              <th scope="col" className="py-2">Waited</th>
              <th scope="col" className="py-2">Processed in</th>
            </tr>
          </thead>
          <tbody>
            {s.recent.map((j) => (
              <tr key={j.finished_at} className="border-b border-border">
                <td className="py-2">{new Date(j.finished_at * 1000).toLocaleString()}</td>
                <td className="py-2">{OUTCOME[j.status] ?? j.status}</td>
                <td className="py-2">{seconds(j.wait_s)}</td>
                <td className="py-2">{seconds(j.run_s)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </div>
  );
}
