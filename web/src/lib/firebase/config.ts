/**
 * Firebase web config from the public env vars. Each `process.env.NEXT_PUBLIC_*` is written out in
 * full so Next inlines it into the browser bundle. API key and auth domain are required. The
 * project id is optional while the auth domain is Firebase's own (`<id>.firebaseapp.com` or
 * `<id>.web.app`), because the id can be read from it; with a custom auth domain it must be set.
 */
export interface FirebaseWebConfig {
  apiKey: string;
  authDomain: string;
  projectId?: string;
  appId?: string;
}

const DEFAULT_AUTH_DOMAIN = /^([a-z0-9-]+)\.(?:firebaseapp\.com|web\.app)$/i;

export function firebaseConfig(): FirebaseWebConfig | null {
  const apiKey = process.env.NEXT_PUBLIC_FIREBASE_API_KEY?.trim();
  const authDomain = process.env.NEXT_PUBLIC_FIREBASE_AUTH_DOMAIN?.trim();
  if (!apiKey || !authDomain) return null;
  const projectId = process.env.NEXT_PUBLIC_FIREBASE_PROJECT_ID?.trim() || DEFAULT_AUTH_DOMAIN.exec(authDomain)?.[1] || undefined;
  const appId = process.env.NEXT_PUBLIC_FIREBASE_APP_ID?.trim() || undefined;
  return { apiKey, authDomain, projectId, appId };
}

export function firebaseConfigured(): boolean {
  return firebaseConfig() !== null;
}
