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
  writeFileSync(join(out, "real_tree_reruns.json"), JSON.stringify(realTreeReruns(readFileSync(join(pa, "sweep.csv"), "utf8")), null, 1) + "\n");
  console.log("sync-results: updated content/pivot_a_v4");
}

/** Lowest and highest CountOnce v4 count over the view samples, per real tree and photo count. */
function realTreeReruns(csv) {
  const [head, ...lines] = csv.trim().split(/\r?\n/);
  const cols = head.split(",");
  const by = new Map();
  for (const line of lines) {
    const v = line.split(",");
    const get = (n) => v[cols.indexOf(n)];
    const m = get("scene_id").match(/^fruitnerf_real_tree_(\d+)$/);
    if (!m || get("status") !== "ok" || get("method") !== "co_v4_vggt") continue;
    const key = `fruitnerf-tree-${m[1]}|${get("n_views")}`;
    by.set(key, [...(by.get(key) ?? []), Number(get("pred"))]);
  }
  const scenes = {};
  for (const [key, preds] of by) {
    const [scene, k] = key.split("|");
    (scenes[scene] ??= []).push({ k: Number(k), low: Math.min(...preds), high: Math.max(...preds), samples: preds.length });
  }
  for (const rows of Object.values(scenes)) rows.sort((a, b) => a.k - b.k);
  return { source: "results/pivot_a_v4/sweep.csv", method: "co_v4_vggt", scenes };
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
for (const f of ["scores.csv", "index.csv", "synth_only_pooled.csv"]) {
  if (existsSync(join(sc, f))) {
    mkdirSync(join(root, "content", "sparsecount"), { recursive: true });
    copyFileSync(join(sc, f), join(root, "content", "sparsecount", f));
    console.log(`sync-results: updated content/sparsecount/${f}`);
  }
}

// The recorded MCP stdio session replayed on /developers (fake worker: shape and wiring only).
const transcript = join(root, "..", "docs", "assets", "mcp_demo_transcript.json");
if (existsSync(transcript)) {
  mkdirSync(join(root, "content", "mcp"), { recursive: true });
  copyFileSync(transcript, join(root, "content", "mcp", "mcp_demo_transcript.json"));
  console.log("sync-results: updated content/mcp/mcp_demo_transcript.json");
}

// Pivot A v5 (G6) and the SparseCount-Synth failure-source split (G7), behind /research#failure-autopsy.
for (const [from, to] of [
  [["pivot_a_v5", "before_after.csv"], ["pivot_a_v5", "before_after.csv"]],
  [["failure_sources_sparsecount.json"], ["failure_sources", "sparsecount.json"]],
]) {
  const src2 = join(root, "..", "results", ...from);
  if (!existsSync(src2)) continue;
  mkdirSync(join(root, "content", to[0]), { recursive: true });
  copyFileSync(src2, join(root, "content", ...to));
  console.log(`sync-results: updated content/${to.join("/")}`);
}

// Q7 SAM 3 video tracking baseline (a baseline row, never the CountOnce method), behind /research.
const q7 = join(root, "..", "results", "sam3_video", "finding.json");
if (existsSync(q7)) {
  mkdirSync(join(root, "content", "sam3_video"), { recursive: true });
  copyFileSync(q7, join(root, "content", "sam3_video", "finding.json"));
  console.log("sync-results: updated content/sam3_video/finding.json");
}

// The completed study queue behind /research ("What the study queue settled"): Q3 detector comparison,
// Q4 oracle check, Q5 final Pivot A rerun, Q6 mask lifting and Q9 v7 singleton pruning.
for (const [dir, files] of [
  ["detector_comparison", ["finding.json", "synthetic_summary.csv", "timing.csv"]],
  ["oracle", ["finding.json"]],
  ["pivot_a_q5", ["finding.json"]],
  ["mask_lift", ["finding.json"]],
  ["pivot_a_v7", ["finding.json"]],
]) {
  for (const f of files) {
    const from = join(root, "..", "results", dir, f);
    if (!existsSync(from)) continue;
    mkdirSync(join(root, "content", dir), { recursive: true });
    copyFileSync(from, join(root, "content", dir, f));
    console.log(`sync-results: updated content/${dir}/${f}`);
  }
}
