/**
 * Public origin for absolute URLs (OG/share-preview images, OAuth). Order: COUNTONCE_PUBLIC_URL,
 * then Vercel's production host, then localhost. Always without a trailing slash.
 */
export function publicOrigin(env: Record<string, string | undefined> = process.env): string {
  const explicit = env.COUNTONCE_PUBLIC_URL?.trim();
  if (explicit) return explicit.replace(/\/+$/, "");
  const vercel = env.VERCEL_PROJECT_PRODUCTION_URL?.trim();
  if (vercel) return `https://${vercel.replace(/^https?:\/\//, "").replace(/\/+$/, "")}`;
  return "http://localhost:3000";
}
