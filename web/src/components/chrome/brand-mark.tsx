import { cn } from "@/lib/utils";

/**
 * The CountOnce mark, vectorised from `public/brand/logo-mark.png`: a camera viewfinder (four corner
 * brackets) framing three squares that step up the diagonal from deep cobalt to a lit cyan: the
 * same object seen again and again, resolved into one bright count.
 *
 * Built for 16 to 24 px on a 24-unit grid: flat shapes, no gradients or filters, so it stays crisp
 * in the header and needs no unique ids when several render on one page; the last square's glow is
 * a soft translucent halo. The bracket colour follows the ground: `--mark-frame` is silver on film
 * and graphite on the light sheet (globals.css).
 */
export function BrandMark({ className, title }: { className?: string; title?: string }) {
  return (
    <svg viewBox="0 0 24 24" className={cn("brand-mark", className)} role={title ? "img" : undefined} aria-hidden={title ? undefined : true}>
      {title && <title>{title}</title>}
      <path
        d="M1.75 7.25V1.75h5.5M16.75 1.75h5.5v5.5M22.25 16.75v5.5h-5.5M7.25 22.25h-5.5v-5.5"
        fill="none"
        stroke="var(--mark-frame)"
        strokeWidth="1.5"
        strokeLinecap="square"
      />
      <rect x="5.1" y="14.9" width="4" height="4" fill="#1f4dd7" />
      <rect x="10" y="10" width="4" height="4" fill="#2968e9" />
      <rect x="13.9" y="4.1" width="6" height="6" rx="1.5" fill="#3bb8fa" opacity="0.3" />
      <rect x="14.9" y="5.1" width="4" height="4" fill="#3bb8fa" />
    </svg>
  );
}
