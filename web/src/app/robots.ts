import type { MetadataRoute } from "next";

import { publicOrigin } from "@/lib/public-origin";

/** Crawl everything public; keep the API proxy, share links and private job pages out. */
export default function robots(): MetadataRoute.Robots {
  return {
    rules: [{ userAgent: "*", allow: "/", disallow: ["/api", "/s/", "/jobs"] }],
    sitemap: `${publicOrigin()}/sitemap.xml`,
  };
}
