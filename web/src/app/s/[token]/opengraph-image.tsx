import { readFile } from "node:fs/promises";
import { join } from "node:path";

import { ImageResponse } from "next/og";

import { sceneMap } from "@/lib/result-view/live";
import { fetchShare } from "@/lib/server/share";

export const alt = "CountOnce result";
export const size = { width: 1200, height: 630 };
export const contentType = "image/png";
export const dynamic = "force-dynamic";

export default async function Image({ params }: { params: Promise<{ token: string }> }) {
  const v = await fetchShare((await params).token);
  const r = v?.result;
  const map = r ? sceneMap(r, null) : null;
  const fill = { seen_once: "#f59e0b", weak: "#eab308", solid: "#4ade80" } as const;
  const mark = `data:image/png;base64,${(await readFile(join(process.cwd(), "public/brand/logo-mark-512.png"))).toString("base64")}`;
  return new ImageResponse(
    (
      <div style={{ width: "100%", height: "100%", display: "flex", flexDirection: "column", justifyContent: "space-between", background: "#0f172a", color: "white", padding: 72, fontFamily: "sans-serif" }}>
        <div style={{ display: "flex", alignItems: "center", gap: 16, fontSize: 36, opacity: 0.9 }}>
          <img src={mark} width={64} height={64} alt="" />
          CountOnce
        </div>
        {r ? (
          <div style={{ display: "flex", flexDirection: "row", justifyContent: "space-between", alignItems: "center" }}>
          <div style={{ display: "flex", flexDirection: "column" }}>
            <div style={{ display: "flex", fontSize: 200, fontWeight: 700, lineHeight: 1 }}>{r.count}</div>
            <div style={{ display: "flex", fontSize: 48, marginTop: 16 }}>{v.prompt}</div>
            <div style={{ display: "flex", fontSize: 32, marginTop: 12, opacity: 0.8 }}>
              {`likely ${r.interval.low}–${r.interval.high}, counted from photos`}
            </div>
          </div>
          {map && (
            <svg width="360" height="360" viewBox="0 0 1 1" data-poster>
              <rect x="0" y="0" width="1" height="1" rx="0.04" fill="#1e293b" />
              {map.cameras.map((c) => (
                <rect key={`c${c.view}`} x={c.x - 0.015} y={c.y - 0.015} width="0.03" height="0.03" fill="#64748b" />
              ))}
              {map.objects.map((o) => (
                <circle key={o.id} cx={o.x} cy={o.y} r="0.04" fill={fill[o.certainty]} />
              ))}
            </svg>
          )}
          </div>
        ) : (
          <div style={{ display: "flex", fontSize: 64 }}>Shared count not available</div>
        )}
        <div style={{ display: "flex", fontSize: 28, opacity: 0.6 }}>Each object counted once</div>
      </div>
    ),
    size,
  );
}
