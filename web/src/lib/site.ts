/**
 * Site-wide links, safe to import from server and client components alike. Deliberately not a
 * "use client" module: a constant exported from one reaches server components as a client
 * reference, and rendering it prints "Attempted to call GITHUB() from the server…" into the page.
 *
 * The repository can be private while the site is public. Repo links render only when
 * NEXT_PUBLIC_REPO_PUBLIC=true; otherwise pages say "Code available on request" instead of
 * linking to a 404. Deep links point at NEXT_PUBLIC_REPO_REF (default `main`).
 */
export const REPO_URL = "https://github.com/shreev2703/countonce";
export const PROFILE_URL = "https://github.com/shreev2703";
export const LINKEDIN_URL = "https://www.linkedin.com/in/shreevbabu";
export const TRY_DEMO = "/demo/fruitnerf-tree-01";
export const CODE_ON_REQUEST = "Code available on request";

/** Pages anyone can open, for the sitemap. Sign-in, uploads, jobs, history and share links stay out. */
export const PUBLIC_ROUTES = ["/", "/how-it-works", "/research", "/developers", "/demo", "/about", "/privacy", "/status"] as const;

/** Read per call (not at import) so tests can flip it; Next inlines NEXT_PUBLIC_* at build time. */
export function repoPublic(): boolean {
  return process.env.NEXT_PUBLIC_REPO_PUBLIC === "true";
}

export function repoRef(): string {
  return process.env.NEXT_PUBLIC_REPO_REF?.trim() || "main";
}

/**
 * A link into the repository at `ref`: "" is the repository home, "#anchor" an anchor in its
 * README, "issues" or "issues/new" the tracker, a path ending in "/" a folder, anything else a file.
 */
export function repoLink(path = "", ref: string = repoRef()): string {
  const p = path.replace(/^\/+/, "");
  if (!p) return REPO_URL;
  if (p.startsWith("#")) return `${REPO_URL}${p}`;
  if (p === "issues" || p.startsWith("issues/")) return `${REPO_URL}/${p}`;
  const r = encodeURIComponent(ref);
  return p.endsWith("/") ? `${REPO_URL}/tree/${r}/${p.replace(/\/+$/, "")}` : `${REPO_URL}/blob/${r}/${p}`;
}

/**
 * A URL that may point into the repository (a leaderboard's `code_url`, say): repository URLs are
 * re-pointed at `repoRef()` and come back null while the repository is private; others pass through.
 */
export function gateRepoUrl(url: string): string | null {
  if (!url.startsWith(REPO_URL)) return url;
  if (!repoPublic()) return null;
  const m = url.slice(REPO_URL.length).match(/^\/(blob|tree)\/[^/]+\/(.+)$/);
  const [, kind, rest] = m ?? [];
  if (!rest) return url;
  return repoLink(kind === "tree" ? `${rest.replace(/\/+$/, "")}/` : rest);
}
