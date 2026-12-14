import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";

import { RepoLink } from "@/components/repo-link";
import { LeaderboardSection } from "@/components/benchmark/leaderboard";
import About from "@/app/about/page";
import { loadLeaderboard } from "@/lib/benchmark";

import { gateRepoUrl, REPO_URL, repoLink } from "./site";

vi.mock("next/navigation", () => ({ usePathname: () => "/about", useRouter: () => ({ push: () => undefined }) }));

const setRepo = (pub: boolean, ref?: string) => {
  vi.stubEnv("NEXT_PUBLIC_REPO_PUBLIC", pub ? "true" : "");
  vi.stubEnv("NEXT_PUBLIC_REPO_REF", ref ?? "");
};
afterEach(() => vi.unstubAllEnvs());

describe("repoLink", () => {
  it("points deep links at NEXT_PUBLIC_REPO_REF, main by default", () => {
    setRepo(true);
    expect(repoLink()).toBe(REPO_URL);
    expect(repoLink("CITATION.cff")).toBe(`${REPO_URL}/blob/main/CITATION.cff`);
    expect(repoLink("bench/sparsecount/")).toBe(`${REPO_URL}/tree/main/bench/sparsecount`);
    expect(repoLink("#reproduce")).toBe(`${REPO_URL}#reproduce`);
    expect(repoLink("issues/new")).toBe(`${REPO_URL}/issues/new`);
    expect(repoLink("docs/API.md", "v0.1.0")).toBe(`${REPO_URL}/blob/v0.1.0/docs/API.md`);
    setRepo(true, "release-1");
    expect(repoLink("docs/API.md")).toBe(`${REPO_URL}/blob/release-1/docs/API.md`);
  });

  it("re-points repository URLs from data files, and hides them while private", () => {
    setRepo(true, "v1");
    expect(gateRepoUrl(`${REPO_URL}/blob/main/bench/sparsecount/baselines.py`)).toBe(`${REPO_URL}/blob/v1/bench/sparsecount/baselines.py`);
    expect(gateRepoUrl("https://example.org/x")).toBe("https://example.org/x");
    setRepo(false);
    expect(gateRepoUrl(`${REPO_URL}/blob/main/x.py`)).toBeNull();
    expect(gateRepoUrl("https://example.org/x")).toBe("https://example.org/x");
  });
});

describe("RepoLink", () => {
  it("links into the repository when it is public", () => {
    setRepo(true);
    const html = renderToStaticMarkup(<RepoLink path="docs/API.md">docs/API.md</RepoLink>);
    expect(html).toContain(`href="${REPO_URL}/blob/main/docs/API.md"`);
  });
  it("never dead-ends while private: no link, and the words say so", () => {
    setRepo(false);
    expect(renderToStaticMarkup(<RepoLink path="docs/API.md">API docs</RepoLink>)).toBe('<span data-repo-private="link">Code available on request</span>');
    const inline = renderToStaticMarkup(
      <RepoLink inline path="docs/API.md">
        docs/API.md
      </RepoLink>,
    );
    expect(inline).not.toContain("href");
    expect(inline).toContain("docs/API.md");
    expect(inline).toContain("(code available on request)");
  });
});

describe("rendered citations", () => {
  const withQuery = (node: React.ReactNode) => <QueryClientProvider client={new QueryClient()}>{node}</QueryClientProvider>;
  const render = () => ({ about: renderToStaticMarkup(withQuery(<About />)), bench: renderToStaticMarkup(<LeaderboardSection board={loadLeaderboard()} />) });

  it("link to GitHub when the repository is public, and never print a client-reference error", () => {
    setRepo(true);
    const { about, bench } = render();
    for (const html of [about, bench]) {
      expect(html).toContain("https://github.com/shreev2703/countonce");
      expect(html).not.toContain("Attempted to call");
    }
    expect(about).toContain(`${REPO_URL}/blob/main/CITATION.cff`);
    expect(about).toContain(`${REPO_URL}/tree/main/bench/sparsecount`);
    expect(bench).toContain(`${REPO_URL}/blob/main/docs/SPARSECOUNT_DATASHEET.md`);
  });

  it("say \"Code available on request\" instead of linking into a private repository", () => {
    setRepo(false);
    const { about, bench } = render();
    for (const html of [about, bench]) {
      expect(html).not.toContain(REPO_URL);
      expect(html).not.toContain("Attempted to call");
    }
    expect(about).toContain("Code available on request");
    expect(about).toContain("CITATION.cff");
    // Other people's work keeps its links.
    expect(about).toContain("https://github.com/shreev2703/vggtProject");
  });
});
