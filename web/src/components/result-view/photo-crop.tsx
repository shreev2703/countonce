import { cn } from "@/lib/utils";

/** Side of the crop window, in the camera's image pixels (the detector's 518 px frame). */
export const CROP_PX = 72;

/**
 * One detection, cropped out of its photo: a CSS window onto the photo at the detection centre,
 * with corner brackets on the sighting. The photo is stretched onto the camera's pixel grid, so the
 * stored `uv` lands exactly where the detector put it (the photos and the camera frame share one
 * field of view; only the resolution differs).
 */
export function PhotoCrop({
  src,
  uv,
  width,
  height,
  tone,
  window: s = CROP_PX,
  className,
  label,
}: {
  src: string;
  uv: [number, number];
  /** Camera image size in pixels. */
  width: number;
  height: number;
  tone: "kept" | "refused" | "neutral";
  window?: number;
  className?: string;
  /** Accessible description; omitted crops are decorative. */
  label?: string;
}) {
  const ox = Math.min(Math.max(uv[0] - s / 2, 0), Math.max(width - s, 0));
  const oy = Math.min(Math.max(uv[1] - s / 2, 0), Math.max(height - s, 0));
  const fx = (uv[0] - ox) / s;
  const fy = (uv[1] - oy) / s;
  const color = tone === "kept" ? "var(--emerald)" : tone === "refused" ? "var(--coral)" : "var(--ink)";
  return (
    <div
      role={label ? "img" : undefined}
      aria-label={label}
      aria-hidden={label ? undefined : true}
      className={cn("relative aspect-square overflow-hidden bg-surface-2", className)}
      style={{
        backgroundImage: `url(${src})`,
        backgroundSize: `${(width / s) * 100}% ${(height / s) * 100}%`,
        backgroundPosition: `${width > s ? (ox / (width - s)) * 100 : 50}% ${height > s ? (oy / (height - s)) * 100 : 50}%`,
        backgroundRepeat: "no-repeat",
      }}
    >
      <svg viewBox="0 0 100 100" className="absolute inset-0 h-full w-full" aria-hidden preserveAspectRatio="none">
        <g fill="none" stroke={color} strokeWidth="2.2" strokeDasharray={tone === "refused" ? "5 4" : undefined} vectorEffect="non-scaling-stroke">
          {(() => {
            const cx = fx * 100;
            const cy = fy * 100;
            const r = 17;
            const k = 7;
            return (
              <path
                d={`M${cx - r} ${cy - r + k}V${cy - r}H${cx - r + k}M${cx + r - k} ${cy - r}H${cx + r}V${cy - r + k}M${cx + r} ${cy + r - k}V${cy + r}H${cx + r - k}M${cx - r + k} ${cy + r}H${cx - r}V${cy + r - k}`}
                vectorEffect="non-scaling-stroke"
              />
            );
          })()}
        </g>
      </svg>
      <span aria-hidden className="pointer-events-none absolute inset-0 shadow-[inset_0_0_0_1px_rgb(255_255_255/0.1),inset_0_-24px_32px_-20px_rgb(5_7_13/0.7)]" />
    </div>
  );
}
