import { apiExchangeEnabled, apiUrl, authSecret } from "./config";
import { newSession } from "./session";

export interface VerifiedIdentity {
  provider: string;
  subject: string;
  name: string;
  email: string | null;
  picture?: string | null;
}

/**
 * Trade a verified identity for an API key and return the sealed session cookie value. Without a
 * CountOnce API (no `COUNTONCE_AUTH_SECRET`, e.g. a worker-only deployment) the session carries
 * the identity alone, with the same `provider:subject` user id the API would have given.
 */
export async function signInUser(p: VerifiedIdentity): Promise<string> {
  const profile = { name: p.name, email: p.email, picture: p.picture ?? null };
  if (!apiExchangeEnabled()) return newSession({ userId: `${p.provider}:${p.subject}`, apiKey: null, ...profile });
  const res = await fetch(`${apiUrl()}/auth/exchange`, {
    method: "POST",
    headers: { "content-type": "application/json", "x-auth-secret": authSecret() },
    body: JSON.stringify({ provider: p.provider, subject: p.subject }),
    cache: "no-store",
  });
  if (!res.ok) throw new Error(`API sign-in exchange failed: HTTP ${res.status}`);
  const out = (await res.json()) as { user_id: string; api_key: string };
  return newSession({ userId: out.user_id, apiKey: out.api_key, ...profile });
}
