/**
 * Build-time reader of the benchmark CSVs in `results/` (server components only; PLAN 17.8).
 * A missing or empty file gives `null`, which the page renders as an empty state.
 */
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";

export interface FujiCell {
  method: string;
  k: number;
  metric: string;
  estimate: number;
  low: number | null;
  high: number | null;
  n: number;
}

export interface FujiSummary {
  cells: FujiCell[];
  protocol: string;
  commit: string;
  dirty: boolean;
  date: string;
}

export interface SynthRow {
  method: string;
  metric: string;
  mean: number;
  lo: number;
  hi: number;
  n: number;
}

/**
 * Where the result CSVs live: `COUNTONCE_RESULTS_DIR`, else the repo's `../results` (local builds),
 * else the committed copy in `content/benchmark` (a Vercel project rooted at `web/` cannot see
 * `../results`). `npm run sync:results` refreshes the committed copy.
 */
export function resultsDir(): string {
  if (process.env.COUNTONCE_RESULTS_DIR) return process.env.COUNTONCE_RESULTS_DIR;
  const repo = join(process.cwd(), "..", "results");
  return existsSync(join(repo, "benchmark_summary.csv")) ? repo : join(process.cwd(), "content", "benchmark");
}

/** The result CSVs read here hold no quoted fields; a quote means the format changed. */
export function parseCsv(text: string): Record<string, string>[] {
  const [head, ...lines] = text.split(/\r?\n/).filter((l) => l !== "");
  if (!head) return [];
  if (text.includes('"')) throw new Error("quoted CSV fields are not supported");
  const cols = head.split(",");
  return lines.map((line) => {
    const cells = line.split(",");
    if (cells.length !== cols.length) throw new Error(`bad CSV row: ${line}`);
    return Object.fromEntries(cols.map((c, i) => [c, cells[i] ?? ""]));
  });
}

function read(dir: string, name: string): Record<string, string>[] {
  const path = join(/*turbopackIgnore: true*/ dir, name);
  return existsSync(path) ? parseCsv(readFileSync(path, "utf8")) : [];
}

function num(s: string | undefined, what: string): number {
  const v = Number(s);
  if (s === undefined || s === "" || !Number.isFinite(v)) throw new Error(`bad number in ${what}: ${s}`);
  return v;
}

export function loadFuji(dir = resultsDir()): FujiSummary | null {
  const rows = read(dir, "benchmark_summary.csv").filter((r) => r.dataset === "fuji_sfm");
  const first = rows[0];
  if (!first) return null;
  return {
    protocol: first.protocol ?? "",
    commit: (first.git_commit ?? "").replaceAll(";", ", "),
    dirty: first.git_dirty === "true",
    date: (first.timestamp_utc ?? "").slice(0, 10),
    cells: rows.map((r) => ({
      method: r.method ?? "",
      k: num(r.k, "k"),
      metric: r.metric ?? "",
      estimate: num(r.estimate, "estimate"),
      low: r.low ? num(r.low, "low") : null,
      high: r.high ? num(r.high, "high") : null,
      n: num(r.n, "n"),
    })),
  };
}

/** Synthetic association component test; paired-difference rows are left out. */
export function loadSynth(dir = resultsDir()): SynthRow[] | null {
  const rows = read(dir, "v3_capped_synth_eval.csv").filter((r) => !r.method?.includes("-minus-"));
  if (rows.length === 0) return null;
  return rows.map((r) => ({
    method: r.method ?? "",
    metric: r.metric ?? "",
    mean: num(r.mean, "mean"),
    lo: num(r.lo, "lo"),
    hi: num(r.hi, "hi"),
    n: num(r.n, "n"),
  }));
}

export interface ErrorViewsPoint {
  method: string;
  k: number;
  mae: number;
  low: number | null;
  high: number | null;
  n: number;
}

export interface ErrorViewsPanel {
  dataset: string;
  title: string;
  protocol: string;
  points: ErrorViewsPoint[];
}

export interface ErrorViews {
  methods: { id: string; label: string; color: string }[];
  panels: ErrorViewsPanel[];
}

/** Written by `python -m bench.figures --error-vs-views`; a missing or unreadable file gives `null`. */
export function loadErrorViews(): ErrorViews | null {
  const path = join(/*turbopackIgnore: true*/ process.cwd(), "content", "benchmark", "error_vs_views.json");
  if (!existsSync(path)) return null;
  try {
    const d = JSON.parse(readFileSync(path, "utf8")) as ErrorViews;
    return Array.isArray(d.panels) && Array.isArray(d.methods) ? d : null;
  } catch {
    return null;
  }
}

export interface LeaderboardRow {
  method: string;
  label: string;
  date: string;
  codeUrl: string;
  k: number;
  nScored: number;
  nExpected: number | null;
  mape: number;
  ciLow: number;
  ciHigh: number;
  signed: number;
  nUnanswered: number | null;
  domains: { domain: string; n: number; mape: number }[];
}

export interface Leaderboard {
  rows: LeaderboardRow[];
  domains: string[];
}

/**
 * Oracle controls, not submissions: true cameras and depth stand in for the reconstruction, on the
 * 70 Synth scenes only. Ranking them next to 79-scene rows is the comparison GATES withdrew, so the
 * leaderboard leaves them out; the matched 70-scene table (`loadSynthPooled`) shows them.
 */
export const CONTROL_METHODS = new Set(["countonce-v2-knowncam", "countonce-v4-knowncam"]);

function sparsecountDir(): string {
  const repo = join(process.cwd(), "..", "bench", "sparsecount", "submissions");
  return existsSync(join(repo, "scores.csv")) ? repo : join(process.cwd(), "content", "sparsecount");
}

/** SparseCount leaderboard from the committed `scores.csv` and `index.csv`; `null` when there are no scores. */
export function loadLeaderboard(dir = sparsecountDir()): Leaderboard | null {
  const scores = read(dir, "scores.csv");
  const index = new Map(read(dir, "index.csv").map((r) => [r.method ?? "", r]));
  const all = scores.filter((r) => r.domain === "ALL" && !CONTROL_METHODS.has(r.method ?? ""));
  if (all.length === 0) return null;
  const rows = all.map((r): LeaderboardRow => {
    const meta = index.get(r.method ?? "");
    return {
      method: r.method ?? "",
      label: meta?.label || (r.method ?? ""),
      date: meta?.date ?? "",
      codeUrl: meta?.code_url ?? "",
      k: num(r.k, "k"),
      nScored: num(r.n_scored, "n_scored"),
      nExpected: r.n_expected_test ? num(r.n_expected_test, "n_expected_test") : null,
      mape: num(r.mape, "mape"),
      ciLow: num(r.mape_ci_low, "mape_ci_low"),
      ciHigh: num(r.mape_ci_high, "mape_ci_high"),
      signed: num(r.signed_error, "signed_error"),
      nUnanswered: r.n_unanswered ? num(r.n_unanswered, "n_unanswered") : null,
      domains: scores
        .filter((d) => d.method === r.method && d.k === r.k && d.domain !== "ALL")
        .map((d) => ({ domain: d.domain ?? "", n: num(d.n_scored, "n_scored"), mape: num(d.mape, "mape") })),
    };
  });
  rows.sort((a, b) => a.mape - b.mape);
  const domains = [...new Set(rows.flatMap((r) => r.domains.map((d) => d.domain)))].sort();
  return { rows, domains };
}

export interface PooledRow {
  method: string;
  k: number;
  nScenes: number;
  mape: number;
  signed: number;
  mae: number;
}

/** The matched 70-scene SparseCount-Synth comparison, one row per method. */
export interface SynthPooled {
  rows: PooledRow[];
  get: (method: string) => PooledRow | undefined;
}

/**
 * Every method pooled over the same 70 SparseCount-Synth test scenes
 * (`synth_only_pooled.csv`, written by `scripts/pool_synth_scores.py`): the only fair way to set the
 * true-camera rows, which exist on Synth only, next to the others. `null` when the file is missing.
 */
export function loadSynthPooled(dir = sparsecountDir()): SynthPooled | null {
  const rows = read(dir, "synth_only_pooled.csv").map(
    (r): PooledRow => ({
      method: r.method ?? "",
      k: num(r.k, "k"),
      nScenes: num(r.n_scenes, "n_scenes"),
      mape: num(r.mape, "mape"),
      signed: num(r.signed_error, "signed_error"),
      mae: num(r.mae, "mae"),
    }),
  );
  if (rows.length === 0) return null;
  return { rows, get: (m) => rows.find((r) => r.method === m) };
}
