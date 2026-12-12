// Copies the public benchmark summary into web/content/benchmark so a deploy rooted at web/ has it.
import { copyFileSync, existsSync, mkdirSync } from "node:fs";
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

// Pivot A: the per-scene table behind the /research heatmap.
const pa = join(root, "..", "results", "pivot_a", "per_tree.csv");
if (existsSync(pa)) {
  mkdirSync(join(root, "content", "pivot_a"), { recursive: true });
  copyFileSync(pa, join(root, "content", "pivot_a", "per_tree.csv"));
  console.log("sync-results: updated content/pivot_a/per_tree.csv");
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
