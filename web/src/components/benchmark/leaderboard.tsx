import type { Leaderboard } from "@/lib/benchmark";

const REPO = "https://github.com/shreev2703/countonce";

/** SparseCount leaderboard, sorted by MAPE. Numbers come from committed score files only. */
export function LeaderboardSection({ board }: { board: Leaderboard | null }) {
  return (
    <section aria-labelledby="leaderboard" className="mt-12" data-testid="leaderboard">
      <h2 id="leaderboard" className="text-2xl font-semibold">SparseCount leaderboard</h2>
      {board ? (
        <>
          <p className="mt-2 max-w-2xl text-sm text-muted-foreground">
            Counting from a few photos per scene. MAPE is the mean absolute percentage error (lower is better); signed
            error is the mean of predicted minus true count (negative means undercounting). The interval is a 95%
            scene-bootstrap range. Each method is scored only on the scenes it has predictions for (the Scenes column), so n is small and the intervals are
            wide, and rows are not scored on the same scenes: differences between neighbouring rows are mostly not significant.
          </p>
          <div className="mt-3 overflow-x-auto" tabIndex={0} role="region" aria-label="Leaderboard values">
            <table className="tabular w-full text-sm">
              <thead>
                <tr className="border-b border-border text-left">
                  <th scope="col" className="py-2 pr-4">Method</th>
                  <th scope="col" className="py-2 pr-4">Photos</th>
                  <th scope="col" className="py-2 pr-4">MAPE %</th>
                  <th scope="col" className="py-2 pr-4">95% interval</th>
                  <th scope="col" className="py-2 pr-4">Signed error</th>
                  <th scope="col" className="py-2 pr-4">Scenes</th>
                  {board.domains.map((d) => (
                    <th key={d} scope="col" className="py-2 pr-4">MAPE % {d}</th>
                  ))}
                  <th scope="col" className="py-2 pr-4">Date</th>
                  <th scope="col" className="py-2 pr-4">Code</th>
                </tr>
              </thead>
              <tbody>
                {board.rows.map((r) => (
                  <tr key={`${r.method}-${r.k}`} className="border-b border-border" data-testid="leaderboard-row">
                    <th scope="row" className="py-2 pr-4 text-left font-medium">{r.label}</th>
                    <td className="py-2 pr-4">{r.k}</td>
                    <td className="py-2 pr-4">{r.mape.toFixed(1)}</td>
                    <td className="whitespace-nowrap py-2 pr-4">[{r.ciLow.toFixed(1)}, {r.ciHigh.toFixed(1)}]</td>
                    <td className="py-2 pr-4">{r.signed.toFixed(1)}</td>
                    <td className="whitespace-nowrap py-2 pr-4">{r.nScored}{r.nExpected ? ` of ${r.nExpected}` : ""}
                      {r.nUnanswered !== null ? ` (${r.nUnanswered} unanswered, not imputed)` : ""}</td>
                    {board.domains.map((d) => {
                      const c = r.domains.find((x) => x.domain === d);
                      return (
                        <td key={d} className="whitespace-nowrap py-2 pr-4">
                          {c ? `${c.mape.toFixed(1)} (n=${c.n})` : "not measured"}
                        </td>
                      );
                    })}
                    <td className="whitespace-nowrap py-2 pr-4">{r.date || "n/a"}</td>
                    <td className="py-2 pr-4">
                      {r.codeUrl ? <a className="underline" href={r.codeUrl}>source</a> : "n/a"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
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
          <a className="underline" href={`${REPO}/blob/main/docs/SPARSECOUNT_DATASHEET.md`}>SparseCount datasheet</a>.
        </li>
      </ol>
    </section>
  );
}
