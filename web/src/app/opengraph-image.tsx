import { readFile } from "node:fs/promises";
import { join } from "node:path";

import { ImageResponse } from "next/og";

export const alt = "CountOnce: count things from a few photos, each object once";
export const size = { width: 1200, height: 630 };
export const contentType = "image/png";

/** The site-wide social card: the brand mark on film, the wordmark and one honest line. */
export default async function Image() {
  const mark = await readFile(join(process.cwd(), "public/brand/logo-mark-512.png"));
  const src = `data:image/png;base64,${mark.toString("base64")}`;
  return new ImageResponse(
    (
      <div
        style={{
          width: "100%",
          height: "100%",
          display: "flex",
          flexDirection: "column",
          justifyContent: "space-between",
          background: "linear-gradient(160deg, #0d1630 0%, #05070d 60%)",
          color: "#f4f6fa",
          padding: 80,
          fontFamily: "sans-serif",
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: 28 }}>
          <img src={src} width={132} height={132} alt="" />
          <div style={{ display: "flex", fontSize: 72, fontWeight: 600, letterSpacing: -2 }}>CountOnce</div>
        </div>
        <div style={{ display: "flex", flexDirection: "column", gap: 18 }}>
          <div style={{ display: "flex", fontSize: 54, lineHeight: 1.1, maxWidth: 960 }}>
            Count things from a few photos, each object once.
          </div>
          <div style={{ display: "flex", fontSize: 28, color: "#9aa7b9" }}>
            Open research prototype · every merge checkable in 3D
          </div>
        </div>
      </div>
    ),
    size,
  );
}
