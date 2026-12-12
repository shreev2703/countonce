// Layout telemetry for scripts/scout_intel.py (design brief). Prints a JSON array to stdout.
// Uses the Playwright already installed under web/node_modules (read only).
const path = require("path");
const { chromium } = require(path.join(__dirname, "..", "web", "node_modules", "playwright"));

async function measure(page) {
  return page.evaluate(() => {
    const vis = (el) => {
      const r = el.getBoundingClientRect();
      const s = getComputedStyle(el);
      return r.width > 0 && r.height > 0 && s.visibility !== "hidden" && s.display !== "none";
    };
    const px = (el) => Math.round(parseFloat(getComputedStyle(el).fontSize));
    const textEls = [...document.querySelectorAll("h1,h2,h3,h4,p,li,a,span,button")].filter(
      (e) => vis(e) && e.textContent.trim().length > 1
    );
    const sizes = {};
    for (const e of textEls) sizes[px(e)] = (sizes[px(e)] || 0) + 1;
    const typeScale = Object.keys(sizes).map(Number).sort((a, b) => b - a).slice(0, 6);
    const ps = [...document.querySelectorAll("p")].filter(vis);
    const bodyCounts = {};
    for (const p of ps) bodyCounts[px(p)] = (bodyCounts[px(p)] || 0) + 1;
    const body = Number(Object.entries(bodyCounts).sort((a, b) => b[1] - a[1])[0]?.[0] || px(document.body));
    const headings = [...document.querySelectorAll("h1,h2")].filter(vis);
    const h1el = headings.sort((a, b) => px(b) - px(a))[0];
    const fonts = [...new Set(textEls.slice(0, 200).map((e) => getComputedStyle(e).fontFamily.split(",")[0].replace(/["']/g, "").trim()))];
    const nav = document.querySelector("nav, header");
    const navLinks = nav ? [...nav.querySelectorAll("a")].filter(vis).length : 0;
    const sections = [...document.querySelectorAll("section, main > div, article > section")].filter(vis);
    const tops = sections.map((s) => s.getBoundingClientRect()).sort((a, b) => a.top - b.top);
    const gaps = [];
    for (let i = 1; i < tops.length; i++) gaps.push(Math.max(0, tops[i].top - tops[i - 1].bottom));
    gaps.sort((a, b) => a - b);
    const gridFlex = [...document.querySelectorAll("*")].filter((e) => {
      const d = getComputedStyle(e).display;
      return (d === "grid" || d === "inline-grid") && e.children.length >= 3 && vis(e);
    }).length;
    const widths = ps.map((p) => p.getBoundingClientRect().width).sort((a, b) => a - b);
    const textColMax = Math.round(widths[Math.floor(widths.length * 0.9)] || 0);
    // first non-transparent background of body, then html; transparent all the way = white
    const opaque = [document.body, document.documentElement]
      .map((e) => getComputedStyle(e).backgroundColor.match(/[\d.]+/g)?.map(Number) || [])
      .find((c) => c.length >= 3 && (c.length < 4 || c[3] > 0)) || [255, 255, 255];
    const darkBg = (opaque[0] + opaque[1] + opaque[2]) / 3 < 80;
    const vh = window.innerHeight;
    const inFold = (e) => e.getBoundingClientRect().top < vh && e.getBoundingClientRect().bottom > 0;
    const foldText = textEls.filter(inFold).map((e) => e.textContent.trim()).join(" ");
    const ctas = [...document.querySelectorAll("a, button")].filter((e) => vis(e) && inFold(e) && (e.tagName === "BUTTON" || /button|btn|cta/i.test(e.className || ""))).length;
    const interactive = ["canvas", "video", "iframe", "model-viewer"].filter((t) => [...document.querySelectorAll(t)].some((e) => vis(e) && inFold(e))).join("+");
    // whitespace share: sample a grid over the first viewport, count points with no text/media under them
    let empty = 0, total = 0;
    for (let x = 20; x < window.innerWidth; x += 40) for (let y = 20; y < vh; y += 40) {
      total++;
      const el = document.elementFromPoint(x, y);
      const tag = el ? el.tagName : "";
      const hasText = el && [...el.childNodes].some((n) => n.nodeType === 3 && n.textContent.trim());
      if (!el || (!hasText && !["IMG", "CANVAS", "VIDEO", "SVG", "svg", "path", "IFRAME", "BUTTON", "INPUT"].includes(tag))) empty++;
    }
    return {
      pageHeight: document.documentElement.scrollHeight,
      h1: h1el ? px(h1el) : 0,
      body,
      typeScale,
      fonts,
      navLinks,
      buttons: [...document.querySelectorAll("button, a[role=button]")].filter(vis).length,
      canvas: document.querySelectorAll("canvas").length,
      video: document.querySelectorAll("video").length,
      svg: document.querySelectorAll("svg").length,
      sections: sections.length,
      sectionGap: Math.round(gaps[Math.floor(gaps.length / 2)] || 0),
      gridFlex,
      textColMax,
      darkBg,
      whitespace: Math.round((100 * empty) / Math.max(total, 1)),
      hero: { words: foldText.split(/\s+/).filter(Boolean).length, ctas, interactive, headline: h1el ? h1el.textContent.trim().replace(/\s+/g, " ") : "" },
    };
  });
}

(async () => {
  const browser = await chromium.launch();
  const out = [];
  for (const url of process.argv.slice(2)) {
    const ctx = await browser.newContext({ viewport: { width: 1440, height: 900 }, userAgent: "Mozilla/5.0 (X11; Linux x86_64) scout-intel/1.0" });
    const page = await ctx.newPage();
    try {
      const resp = await page.goto(url, { waitUntil: "networkidle", timeout: 45000 }).catch(() => page.goto(url, { waitUntil: "load", timeout: 45000 }));
      await page.waitForTimeout(1500);
      out.push({ url, status: resp ? resp.status() : 0, ...(await measure(page)) });
    } catch (e) {
      out.push({ url, error: String(e.message || e).split("\n")[0] });
    }
    await ctx.close();
  }
  await browser.close();
  process.stdout.write(JSON.stringify(out));
})();
