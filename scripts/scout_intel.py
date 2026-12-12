# ruff: noqa: E501
"""Zero-AI-token intel scout: papers, OSS repos and design telemetry -> compact briefs.

    python scripts/scout_intel.py [papers] [oss] [design]   # default: all three

Writes ``docs/intel/{papers_3d_counting,oss_benchmarks,design_benchmarks}.md`` (each < 250
lines). Data comes from public APIs (arXiv, Semantic Scholar, GitHub) and a headless Chromium
run (``scripts/scout_layout.cjs``, uses the Playwright already installed under web/node_modules;
nothing in web/ is modified). No API keys needed; set GITHUB_TOKEN to raise the GitHub limit.
The "trick" and "metric" columns are extracted from abstracts by keyword rules, not by a model,
so read them as pointers, not summaries.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from datetime import date
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "intel"
UA = {"User-Agent": "scout-intel/1.0 (research brief script)"}
TODAY = date.today().isoformat()

PAPER_TOPICS = {
    "Multi-view 3D object counting": [
        "multi-view object counting 3D",
        "counting objects across multiple views duplicate",
        "fruit counting multi-view 3D reconstruction",
    ],
    "Feed-forward correspondence (VGGT / MASt3R / DUSt3R)": [
        "VGGT visual geometry grounded transformer",
        "MASt3R matching 3D",
        "DUSt3R multi-view reconstruction",
    ],
    "Robust track triangulation (Huber / IRLS / RANSAC)": [
        "robust triangulation",
        "outlier robust triangulation multi-view",
        "robust multiview triangulation RANSAC",
        "track triangulation outliers structure from motion",
    ],
    "Cycle-consistent multi-view matching": [
        "cycle consistent multi-view matching permutation synchronization",
        "multi-object association across views spectral",
    ],
    "Open-vocabulary counting and detection": [
        "CountGD open-world counting",
        "open vocabulary object counting",
        "FruitNeRF fruit counting neural radiance",
    ],
}
TRICK_RULES = [
    (r"cycle[- ]consisten", "cycle consistency"),
    (r"spectral|eigen", "spectral relaxation"),
    (r"permutation synchroni", "permutation sync"),
    (r"ransac", "RANSAC"),
    (r"huber|irls|reweighted", "robust loss / IRLS"),
    (r"bundle adjust", "bundle adjustment"),
    (r"transformer", "transformer"),
    (r"pointmap|point map", "pointmaps"),
    (r"feed[- ]forward", "feed-forward"),
    (r"exemplar", "exemplar prompts"),
    (r"open[- ]vocabulary|open[- ]world|text prompt", "text prompts"),
    (r"density map", "density map"),
    (r"nerf|radiance field", "NeRF"),
    (r"gaussian splat", "3D Gaussians"),
    (r"graph", "graph formulation"),
    (r"uncertain", "uncertainty"),
    (r"self[- ]supervis", "self-supervised"),
    (r"synthetic", "synthetic data"),
    (r"next[- ]best[- ]view|active", "active view selection"),
]
METRIC_RULES = [
    r"(?:MAE|RMSE|MAPE|AUC|mAP|F1|accuracy|precision|recall)[^.;]{0,40}?\d+(?:\.\d+)?\s*%?",
    r"\d+(?:\.\d+)?\s*%\s*(?:improvement|reduction|lower|higher|better)",
    r"(?:reduc|improv|outperform)\w*[^.;]{0,50}?\d+(?:\.\d+)?\s*%?",
]
REPO_RE = re.compile(r"https?://(?:github\.com|gitlab\.com|huggingface\.co)/[\w.\-/]+", re.I)


def _get(url: str, **kw) -> requests.Response | None:
    for attempt in range(4):
        try:
            r = requests.get(url, headers={**UA, **kw.pop("headers", {})}, timeout=30, **kw)
        except requests.RequestException as e:
            print(f"  net error {e.__class__.__name__} on {url[:80]}", file=sys.stderr)
            time.sleep(2 + attempt * 3)
            continue
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(3 + attempt * 5)
            continue
        return r
    return None


def _clean(t: str) -> str:
    return re.sub(r"\s+", " ", t or "").strip()


def _tricks(text: str) -> str:
    low = text.lower()
    found = [name for pat, name in TRICK_RULES if re.search(pat, low)]
    return ", ".join(dict.fromkeys(found)) or "-"


def _metric(text: str) -> str:
    for pat in METRIC_RULES:
        m = re.search(pat, text, re.I)
        if m:
            return _clean(m.group(0))[:70].replace("|", "/")
    return "-"


def arxiv(query: str, n: int = 8) -> list[dict]:
    q = " AND ".join(f"all:{w}" for w in query.split()[:4])
    r = _get(
        "http://export.arxiv.org/api/query",
        params={"search_query": q, "max_results": n, "sortBy": "relevance"},
    )
    if r is None or r.status_code != 200:
        return []
    ns = {"a": "http://www.w3.org/2005/Atom"}
    out = []
    for e in ET.fromstring(r.text).findall("a:entry", ns):
        year = int((e.findtext("a:published", "", ns) or "0000")[:4] or 0)
        if year < 2024:
            continue
        abs_ = _clean(e.findtext("a:summary", "", ns))
        links = [ln.get("href", "") for ln in e.findall("a:link", ns)]
        out.append(
            {
                "title": _clean(e.findtext("a:title", "", ns)),
                "year": year,
                "url": next((u for u in links if "/abs/" in u), links[0] if links else ""),
                "abstract": abs_,
                "cites": None,
                "src": "arXiv",
            }
        )
    time.sleep(3.1)  # arXiv asks for >= 3 s between calls
    return out


def s2(query: str, n: int = 8) -> list[dict]:
    r = _get(
        "https://api.semanticscholar.org/graph/v1/paper/search",
        params={
            "query": query,
            "limit": n,
            "year": "2024-2026",
            "fields": "title,year,abstract,citationCount,externalIds,url",
        },
    )
    time.sleep(1.5)
    if r is None or r.status_code != 200:
        return []
    out = []
    for p in r.json().get("data", []) or []:
        ax = (p.get("externalIds") or {}).get("ArXiv")
        out.append(
            {
                "title": _clean(p.get("title", "")),
                "year": p.get("year") or 0,
                "url": f"https://arxiv.org/abs/{ax}" if ax else p.get("url", ""),
                "abstract": _clean(p.get("abstract") or ""),
                "cites": p.get("citationCount"),
                "src": "S2",
            }
        )
    return out


def papers_brief() -> str:
    lines = [
        "# Papers brief: multi-view 3D counting and its building blocks",
        "",
        f"Generated {TODAY} by `scripts/scout_intel.py papers` from the arXiv and Semantic Scholar "
        "APIs (2024-2026). Trick and metric columns are keyword extractions from the abstract, "
        "not summaries; repo is the first code link found in the abstract.",
        "",
    ]
    seen: set[str] = set()
    for topic, queries in PAPER_TOPICS.items():
        rows: list[dict] = []
        for q in queries:
            for p in arxiv(q) + s2(q):
                key = re.sub(r"\W", "", p["title"].lower())[:60]
                if not p["title"] or key in seen:
                    continue
                seen.add(key)
                rows.append(p)
        rows.sort(key=lambda p: (-(p["cites"] or 0), -int(p["year"] or 0)))
        lines += [
            f"## {topic}",
            "",
            "| year | title | trick | metric (abstract) | cites | repo |",
            "|---|---|---|---|---|---|",
        ]
        for p in rows[:12]:
            repo = REPO_RE.search(p["abstract"])
            title = p["title"][:90].replace("|", "/")
            lines.append(
                f"| {p['year']} | [{title}]({p['url']}) | {_tricks(p['abstract'])} | "
                f"{_metric(p['abstract'])} | {p['cites'] if p['cites'] is not None else '-'} | "
                f"{repo.group(0).rstrip('.') if repo else '-'} |"
            )
        if not rows:
            lines.append("| - | (no results: API unavailable or empty) | | | | |")
        lines.append("")
    return "\n".join(lines[:245]) + "\n"


OSS_REPOS = [
    "nerfstudio-project/nerfstudio",
    "facebookresearch/vggt",
    "nerfstudio-project/viser",
    "roboflow/supervision",
    "naver/mast3r",
    "naver/dust3r",
    "IDEA-Research/GroundingDINO",
    "niki-amini-naieni/CountGD",
    "meyerls/FruitNeRF",
    "colmap/glomap",
]


def _readme_traits(md: str) -> dict[str, object]:
    low = md.lower()
    heads = re.findall(r"^#{1,3}\s+(.+)$", md, re.M)
    return {
        "lines": md.count("\n"),
        "badges": len(re.findall(r"!\[[^\]]*\]\(https://img\.shields\.io", md)),
        "images_gifs": len(re.findall(r"\.(?:gif|mp4|webp|png|jpg)\b", low)),
        "code_blocks": md.count("```") // 2,
        "pip_install": "pip install" in low,
        "one_liner_cli": bool(re.search(r"^\s*(?:ns-|viser|python -m|\$ )\S+", md, re.M)),
        "colab_or_demo": bool(re.search(r"colab|huggingface\.co/spaces|demo", low)),
        "citation": "bibtex" in low or "@article" in low or "@inproceedings" in low,
        "headings": [_clean(h)[:40] for h in heads[:10]],
    }


def oss_brief() -> str:
    tok = os.environ.get("GITHUB_TOKEN")
    hdr = {
        "Accept": "application/vnd.github+json",
        **({"Authorization": f"Bearer {tok}"} if tok else {}),
    }
    lines = [
        "# OSS benchmark brief: top 3D / multi-view ML repos",
        "",
        f"Generated {TODAY} by `scripts/scout_intel.py oss` from the GitHub REST API. README traits "
        "are counted mechanically (badges, media, code blocks, install line, demo links).",
        "",
        "| repo | stars | forks | open issues | last push | licence | topics |",
        "|---|---|---|---|---|---|---|",
    ]
    traits: dict[str, dict] = {}
    for full in OSS_REPOS:
        r = _get(f"https://api.github.com/repos/{full}", headers=hdr)
        if r is None or r.status_code != 200:
            lines.append(
                f"| {full} | (unavailable: {getattr(r, 'status_code', 'net')}) | | | | | |"
            )
            continue
        j = r.json()
        lines.append(
            f"| [{full}]({j['html_url']}) | {j['stargazers_count']:,} | {j['forks_count']:,} | "
            f"{j['open_issues_count']:,} | {j['pushed_at'][:10]} | "
            f"{(j.get('license') or {}).get('spdx_id', '-')} | {', '.join(j.get('topics', [])[:5]) or '-'} |"
        )
        rd = _get(
            f"https://api.github.com/repos/{full}/readme",
            headers={**hdr, "Accept": "application/vnd.github.raw"},
        )
        if rd is not None and rd.status_code == 200:
            traits[full] = _readme_traits(rd.text)
    lines += [
        "",
        "## README anatomy",
        "",
        "| repo | lines | badges | media refs | code blocks | pip install | CLI one-liner | demo/colab | citation |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    yn = {True: "yes", False: "no"}
    for full, t in traits.items():
        lines.append(
            f"| {full} | {t['lines']} | {t['badges']} | {t['images_gifs']} | {t['code_blocks']} | "
            f"{yn[t['pip_install']]} | {yn[t['one_liner_cli']]} | {yn[t['colab_or_demo']]} | "
            f"{yn[t['citation']]} |"
        )
    lines += ["", "## First headings (README order)", ""]
    for full, t in traits.items():
        lines.append(f"- **{full}**: " + " / ".join(t["headings"]))
    if traits:
        n = len(traits)
        share = {
            k: sum(bool(t[k]) for t in traits.values())
            for k in ("pip_install", "one_liner_cli", "colab_or_demo", "citation")
        }
        med = sorted(t["lines"] for t in traits.values())[n // 2]
        lines += [
            "",
            "## Patterns (counted, not judged)",
            "",
            f"- {share['pip_install']}/{n} READMEs show a `pip install` line; "
            f"{share['one_liner_cli']}/{n} show a CLI one-liner; {share['colab_or_demo']}/{n} link a "
            f"demo/Colab/Space; {share['citation']}/{n} ship BibTeX.",
            f"- Median README length {med} lines; media references per README: "
            + ", ".join(f"{k.split('/')[1]} {t['images_gifs']}" for k, t in traits.items())
            + ".",
        ]
    return "\n".join(lines[:245]) + "\n"


DESIGN_SITES = [
    "https://linear.app",
    "https://distill.pub",
    "https://vgg-t.github.io",
    "https://viser.studio",
]


def design_brief() -> str:
    js = ROOT / "scripts" / "scout_layout.cjs"
    proc = subprocess.run(
        ["node", str(js), *DESIGN_SITES], capture_output=True, text=True, timeout=600, cwd=ROOT
    )
    if proc.returncode != 0:
        print(proc.stderr[-2000:], file=sys.stderr)
    data = json.loads(proc.stdout or "[]")
    lines = [
        "# Design benchmark brief: layout telemetry",
        "",
        f"Generated {TODAY} by `scripts/scout_intel.py design` (headless Chromium, 1440x900, "
        "full page, `scripts/scout_layout.cjs`). Numbers are measured from computed styles and "
        "bounding boxes; no screenshots were read by a model.",
        "",
        "| site | status | page height px | h1 px | body px | type scale (top 6 px sizes) | fonts | nav links | buttons | canvas/video/svg | sections | median section gap px | grid/flex containers | text-column max px | dark bg |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for d in data:
        if "error" in d:
            lines.append(f"| {d['url']} | error: {d['error'][:60]} |" + " |" * 13)
            continue
        lines.append(
            f"| {d['url']} | {d['status']} | {d['pageHeight']} | {d['h1']} | {d['body']} | "
            f"{', '.join(str(s) for s in d['typeScale'])} | {', '.join(d['fonts'][:3])} | {d['navLinks']} | "
            f"{d['buttons']} | {d['canvas']}/{d['video']}/{d['svg']} | {d['sections']} | "
            f"{d['sectionGap']} | {d['gridFlex']} | {d['textColMax']} | {d['darkBg']} |"
        )
    lines += ["", "## Hero (first viewport)", ""]
    for d in data:
        if "error" in d:
            continue
        h = d["hero"]
        lines.append(
            f"- **{d['url']}**: {h['words']} words above the fold, {h['ctas']} CTAs, "
            f'interactive element: {h["interactive"] or "none"}, largest heading "{h["headline"][:80]}", '
            f"heading/body ratio {round(d['h1'] / max(d['body'], 1), 2)}."
        )
    lines += ["", "## Derived ratios", ""]
    for d in data:
        if "error" in d:
            continue
        ts = d["typeScale"]
        steps = [round(ts[i] / ts[i + 1], 2) for i in range(len(ts) - 1) if ts[i + 1]]
        lines.append(
            f"- **{d['url']}**: type-scale step ratios {steps}; whitespace share of first viewport {d['whitespace']}%."
        )
    return "\n".join(lines[:245]) + "\n"


def main(argv: list[str]) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = {"papers": ("papers_3d_counting.md", papers_brief), "oss": ("oss_benchmarks.md", oss_brief),
            "design": ("design_benchmarks.md", design_brief)}  # fmt: skip
    for name in argv or list(jobs):
        fname, fn = jobs[name]
        text = fn()
        (OUT / fname).write_text(text)
        print(f"wrote docs/intel/{fname} ({text.count(chr(10))} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
