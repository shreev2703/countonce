// Copies the public benchmark summary into web/content/benchmark so a deploy rooted at web/ has it.
import { copyFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const src = join(root, "..", "results", "benchmark_summary.csv");
if (!existsSync(src)) {
  console.log("sync-results: ../results/benchmark_summary.csv not found, keeping the committed copy");
} else {
  mkdirSync(join(root, "content", "benchmark"), { recursive: true });
  copyFileSync(src, join(root, "content", "benchmark", "benchmark_summary.csv"));
  console.log("sync-results: updated content/benchmark/benchmark_summary.csv");
}

// Pivot A v4 (leave-one-scene-out): finding, per-scene table and the signed-error table behind /research.
const pa = join(root, "..", "results", "pivot_a_v4");
if (existsSync(join(pa, "sweep.csv"))) {
  const out = join(root, "content", "pivot_a_v4");
  mkdirSync(out, { recursive: true });
  for (const f of ["finding.json", "per_tree.csv"]) copyFileSync(join(pa, f), join(out, f));
  writeFileSync(join(out, "tracking_table.json"), JSON.stringify(trackingTable(readFileSync(join(pa, "sweep.csv"), "utf8")), null, 1) + "\n");
  console.log("sync-results: updated content/pivot_a_v4");
}

/** Same aggregation as bench/tracking_table.py: mean over view samples per scene, then over scenes. */
function trackingTable(csv) {
  const labels = { sum: "Sum", max: "Max", median: "Median", tracking: "Tracking", co_v2_vggt: "CountOnce v2", co_v4_vggt: "CountOnce v4" };
  const mean = (v) => v.reduce((a, b) => a + b, 0) / v.length;
  // Only the leading columns are read; none of them is quoted.
  const [head, ...lines] = csv.trim().split(/\r?\n/);
  const cols = head.split(",");
  const perScene = new Map();
  for (const line of lines) {
    const v = line.split(",");
    const get = (n) => v[cols.indexOf(n)];
    if (get("status") !== "ok" || !labels[get("method")]) continue;
    const domain = get("scene_id").includes("real") ? "real" : "synthetic";
    const key = [domain, get("method"), get("n_views"), get("scene_id")].join("|");
    if (!perScene.has(key)) perScene.set(key, []);
    perScene.get(key).push((Number(get("pred")) - Number(get("gt"))) / Number(get("gt")));
  }
  const agg = new Map();
  for (const [key, errs] of perScene) {
    const [domain, method, k, scene] = key.split("|");
    for (const kk of [k, "all"]) {
      const id = [domain, method, kk].join("|");
      if (!agg.has(id)) agg.set(id, { scenes: new Set(), signed: [], mape: [] });
      const a = agg.get(id);
      a.scenes.add(scene);
      a.signed.push(mean(errs));
      a.mape.push(mean(errs.map(Math.abs)));
    }
  }
  const rows = [...agg.keys()].sort().map((id) => {
    const [domain, method, k] = id.split("|");
    const a = agg.get(id);
    return { domain, method, k, n_scenes: a.scenes.size, signed: mean(a.signed), mape: mean(a.mape) };
  });
  return { source: "results/pivot_a_v4/sweep.csv", labels, rows };
}

// SparseCount leaderboard: committed scores and the per-method index.
const sc = join(root, "..", "bench", "sparsecount", "submissions");
for (const f of ["scores.csv", "index.csv"]) {
  if (existsSync(join(sc, f))) {
    mkdirSync(join(root, "content", "sparsecount"), { recursive: true });
    copyFileSync(join(sc, f), join(root, "content", "sparsecount", f));
    console.log(`sync-results: updated content/sparsecount/${f}`);
  }
}
