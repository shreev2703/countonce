import { Cite } from "@/components/cite";
import { RepoLink } from "@/components/repo-link";
import type { Leaderboard } from "@/lib/benchmark";
import { gateRepoUrl } from "@/lib/site";

/** A row's source link; "on request" while it points into the private repository. */
function Source({ url }: { url: string }) {
  if (!url) return <>n/a</>;
  const href = gateRepoUrl(url);
  return href ? (
    <a className="underline" href={href}>
      source
    </a>
  ) : (
    <span data-repo-private="link">on request</span>
  );
}

/** SparseCount leaderboard, sorted by MAPE. Numbers come from committed score files only. */
export function LeaderboardSection({ board }: { board: Leaderboard | null }) {
  return (
    <section aria-labelledby="leaderboard" className="mt-12" data-testid="leaderboard">
      <h2 id="leaderboard" className="subhead !text-[1.625rem]">SparseCount leaderboard</h2>
      {board ? (
        <>
          <p className="mt-2 max-w-2xl text-sm text-muted-foreground">
            Counting from a few photos per scene. MAPE is the mean absolute percentage error (lower is better); signed
            error is the mean of predicted minus true count (negative means undercounting). The interval is a 95%
            scene-bootstrap range. Each method is scored only on the scenes it has predictions for (the Scenes column), so n is small and the intervals are
            wide, and rows are not scored on the same scenes: differences between neighbouring rows are mostly not significant.
            The true-camera controls cover the 70 Synth scenes only, so they are left out here and compared on the matched
            scenes above.
          </p>
          <div className="mt-3 overflow-x-auto" tabIndex={0} role="region" aria-label="Leaderboard values">
            <table className="tabular w-full text-xs sm:text-sm">
              <thead>
                <tr className="border-b border-border text-left">
                  <th scope="col" className="py-2 pr-2 sm:pr-4">Method</th>
                  <th scope="col" className="hidden py-2 pr-4 sm:table-cell">Photos</th>
                  <th scope="col" className="py-2 pr-2 sm:pr-4">MAPE %</th>
                  <th scope="col" className="hidden py-2 pr-4 sm:table-cell">95% interval</th>
                  <th scope="col" className="py-2 pr-2 sm:pr-4">Signed error</th>
                  <th scope="col" className="py-2 pr-2 sm:pr-4">Scenes</th>
                  <th scope="col" className="hidden py-2 pr-4 sm:table-cell">Date</th>
                  <th scope="col" className="hidden py-2 pr-4 sm:table-cell">Code</th>
                </tr>
              </thead>
              <tbody>
                {board.rows.map((r) => (
                  <tr key={`${r.method}-${r.k}`} className="border-b border-border" data-testid="leaderboard-row">
                    <th scope="row" className="py-2 pr-2 text-left font-medium sm:pr-4">
                      {r.label}
                      <span className="block font-normal text-muted-foreground sm:hidden">
                        {r.k} photos · [{r.ciLow.toFixed(1)}, {r.ciHigh.toFixed(1)}]
                        {r.codeUrl && (
                          <>
                            {" · "}
                            <Source url={r.codeUrl} />
                          </>
                        )}
                      </span>
                    </th>
                    <td className="hidden py-2 pr-4 sm:table-cell">{r.k}</td>
                    <td className="py-2 pr-2 sm:pr-4">{r.mape.toFixed(1)}</td>
                    <td className="hidden whitespace-nowrap py-2 pr-4 sm:table-cell">[{r.ciLow.toFixed(1)}, {r.ciHigh.toFixed(1)}]</td>
                    <td className="py-2 pr-2 sm:pr-4">{r.signed.toFixed(1)}</td>
                    <td className="py-2 pr-2 sm:pr-4">{r.nScored}{r.nExpected ? ` of ${r.nExpected}` : ""}
                      {r.nUnanswered !== null ? ` (${r.nUnanswered} unanswered, not imputed)` : ""}</td>
                    <td className="hidden whitespace-nowrap py-2 pr-4 sm:table-cell">{r.date || "n/a"}</td>
                    <td className="hidden py-2 pr-4 sm:table-cell">
                      <Source url={r.codeUrl} />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <h3 className="mt-8 text-lg font-semibold">By domain</h3>
          <div className="relative mt-2 overflow-x-auto" tabIndex={0} role="region" aria-label="Leaderboard by domain">
            <table className="tabular w-full min-w-[38rem] text-xs sm:text-sm">
              <thead>
                <tr className="border-b border-border text-left align-bottom">
                  <th scope="col" className="sticky left-0 bg-background py-2 pr-2 sm:pr-4">MAPE % by domain</th>
                  {board.rows.map((r) => (
                    <th key={`${r.method}-${r.k}`} scope="col" className="py-2 pr-3 font-medium">{r.label}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {board.domains.map((d) => (
                  <tr key={d} className="border-b border-border">
                    <th scope="row" className="sticky left-0 bg-background py-2 pr-2 sm:pr-4 text-left font-medium">{d}</th>
                    {board.rows.map((r) => {
                      const c = r.domains.find((x) => x.domain === d);
                      return (
                        <td key={`${r.method}-${r.k}`} className="whitespace-nowrap py-2 pr-3">
                          {c ? (
                            <>
                              {c.mape.toFixed(1)} <span className="text-xs text-muted-foreground">n={c.n}</span>
                            </>
                          ) : (
                            <span className="text-muted-foreground">–<span className="sr-only">not measured</span></span>
                          )}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="mt-2 text-xs text-muted-foreground">A dash means not measured.</p>
          <Cite files="bench/sparsecount/submissions/scores.csv" />
        </>
      ) : (
        <p data-testid="leaderboard-empty" className="mt-4 rounded-lg border border-dashed border-border p-6 text-muted-foreground">
          No scores committed yet.
        </p>
      )}
      <h3 className="mt-6 text-lg font-semibold">Submit your method</h3>
      <ol className="mt-2 max-w-2xl list-decimal pl-5 text-sm text-muted-foreground">
        <li>Write a submission file in the <code>sparsecount-submission/1</code> format: one predicted count per scene.</li>
        <li>Score it locally with <code>python -m bench.sparsecount.evaluate submission.json --split test</code>.</li>
        <li>
          Open a pull request adding the file to <code>bench/sparsecount/submissions/</code> and a row to{" "}
          <code>index.csv</code>. Details are in the{" "}
          <RepoLink inline path="docs/SPARSECOUNT_DATASHEET.md" className="underline">
            SparseCount datasheet
          </RepoLink>.
        </li>
      </ol>
    </section>
  );
}
