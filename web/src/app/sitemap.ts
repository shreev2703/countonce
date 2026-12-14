import type { MetadataRoute } from "next";

import { listDemoScenes } from "@/lib/demo-index";
import { publicOrigin } from "@/lib/public-origin";
import { PUBLIC_ROUTES } from "@/lib/site";

export default function sitemap(): MetadataRoute.Sitemap {
  const origin = publicOrigin();
  const pages: MetadataRoute.Sitemap = PUBLIC_ROUTES.map((path) => ({
    url: path === "/" ? origin : `${origin}${path}`,
    changeFrequency: path === "/status" ? "hourly" : "weekly",
    priority: path === "/" ? 1 : path === "/demo" || path === "/research" ? 0.8 : 0.6,
  }));
  const scenes: MetadataRoute.Sitemap = listDemoScenes().map((s) => ({
    url: `${origin}/demo/${encodeURIComponent(s.id)}`,
    changeFrequency: "monthly",
    priority: s.synthetic ? 0.4 : 0.7,
  }));
  return [...pages, ...scenes];
}
