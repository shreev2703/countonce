import Link from "next/link";
import { PageShell } from "@/components/chrome/site-chrome";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { firebaseConfig } from "@/lib/firebase/config";
import { safeNext } from "@/lib/safe-next";
import { devAuthEnabled, googleConfig, sessionConfigured } from "@/lib/server/config";
import { getSession } from "@/lib/server/session";
import { TRY_DEMO } from "@/lib/site";

import { FirebaseSignIn } from "./firebase-sign-in";

export const metadata = {
  title: "Sign in · CountOnce",
  description: "Sign in with Google to count your own photos. The demo needs no account.",
  robots: { index: false },
};
export const dynamic = "force-dynamic";

const ERRORS: Record<string, string> = {
  google_not_configured: "Google sign-in is not set up on this server.",
  oauth_state: "The sign-in took too long or was interrupted. Try again.",
  oauth_exchange: "Google did not accept the sign-in. Try again.",
  oauth_claims: "Google returned an unexpected account. Try again.",
};

export default async function SignInPage({ searchParams }: { searchParams: Promise<{ next?: string; error?: string }> }) {
  const { next, error } = await searchParams;
  const dest = safeNext(next);
  const fb = firebaseConfig();
  const sessions = sessionConfigured();
  const firebase = Boolean(fb?.projectId) && sessions;
  const google = googleConfig() !== null;
  const dev = devAuthEnabled();
  const session = sessions ? await getSession() : null;
  return (
    <PageShell>
      <div className="mx-auto flex max-w-md flex-col gap-4 px-4 py-12">
        <h1 className="display-lg">Sign in</h1>
        <p className="text-muted-foreground">Sign in with Google to count your own photos. The demo needs no account.</p>
        {error && (
          <p role="alert" className="rounded-md border border-status-rejected p-3 text-sm">
            {ERRORS[error] ?? "Sign-in failed."}
          </p>
        )}
        <Card className="flex flex-col gap-3">
          {session ? (
            <div className="flex flex-col gap-3" data-testid="signed-in">
              <p className="text-sm">
                Signed in as <strong>{session.name}</strong>
                {session.email && session.email !== session.name ? <span className="text-muted-foreground"> ({session.email})</span> : null}.
              </p>
              <Button asChild size="lg">
                <Link href={dest}>Continue</Link>
              </Button>
              <form action="/api/auth/signout" method="post" className="flex flex-col">
                <Button type="submit" variant="outline">
                  Sign out
                </Button>
              </form>
            </div>
          ) : firebase ? (
            <FirebaseSignIn next={dest} />
          ) : google ? (
            <Button asChild size="lg">
              <a href={`/api/auth/google?next=${encodeURIComponent(dest)}`}>Continue with Google</a>
            </Button>
          ) : (
            <SetupSteps
              set={{
                NEXT_PUBLIC_FIREBASE_API_KEY: Boolean(fb?.apiKey),
                NEXT_PUBLIC_FIREBASE_AUTH_DOMAIN: Boolean(fb?.authDomain),
                NEXT_PUBLIC_FIREBASE_PROJECT_ID: Boolean(process.env.NEXT_PUBLIC_FIREBASE_PROJECT_ID?.trim()),
                NEXT_PUBLIC_FIREBASE_APP_ID: Boolean(fb?.appId),
                COUNTONCE_SESSION_SECRET: sessions,
              }}
            />
          )}
          {!session && (
            <Button asChild size="lg" variant={firebase || google ? "ghost" : "default"}>
              <Link href={TRY_DEMO}>Try demo without signing in</Link>
            </Button>
          )}
          {dev && !session && (
            <form action="/api/auth/dev" method="post" className="flex flex-col gap-2 border-t border-border pt-3" data-testid="dev-signin">
              <p className="text-sm text-muted-foreground">Test sign-in (development only)</p>
              <input type="hidden" name="next" value={dest} />
              <input name="user" defaultValue="tester" aria-label="Test user name" className="h-11 rounded-md border border-border bg-background px-3" />
              <Button type="submit" variant="outline">
                Sign in as test user
              </Button>
            </form>
          )}
        </Card>
      </div>
    </PageShell>
  );
}

const SETUP_ENV = [
  { name: "NEXT_PUBLIC_FIREBASE_API_KEY", need: "required" },
  { name: "NEXT_PUBLIC_FIREBASE_AUTH_DOMAIN", need: "required" },
  { name: "NEXT_PUBLIC_FIREBASE_PROJECT_ID", need: "optional" },
  { name: "NEXT_PUBLIC_FIREBASE_APP_ID", need: "optional" },
  { name: "COUNTONCE_SESSION_SECRET", need: "required" },
] as const;

/** Shown when no Google sign-in is ready: how to turn it on with a free Firebase project. */
function SetupSteps({ set }: { set: Record<(typeof SETUP_ENV)[number]["name"], boolean> }) {
  return (
    <div className="flex flex-col gap-3 text-sm" data-testid="signin-unavailable">
      <p className="font-medium">Google sign-in is not switched on for this deployment yet.</p>
      <ol className="flex list-decimal flex-col gap-1.5 pl-5 text-muted-foreground">
        <li>
          Create a project in the{" "}
          <a href="https://console.firebase.google.com/" className="underline underline-offset-2" target="_blank" rel="noopener noreferrer">
            Firebase console
          </a>{" "}
          (the free Spark plan is enough).
        </li>
        <li>Under Authentication, Sign-in method, enable the Google provider.</li>
        <li>Under Authentication, Settings, Authorized domains, add this site&apos;s domain.</li>
        <li>Under Project settings, add a Web app and copy its config values.</li>
        <li>
          Set these environment variables and rebuild. The project id is needed only with a custom auth domain; the session
          secret is any random string of 16+ characters.
        </li>
      </ol>
      <ul className="flex flex-col gap-1 rounded-md border border-border p-3 font-mono text-xs">
        {SETUP_ENV.map(({ name, need }) => (
          <li key={name} className="flex flex-wrap justify-between gap-x-3">
            <span className="break-all">{name}</span>
            <span className={set[name] ? "text-foreground" : "text-muted-foreground"}>{set[name] ? "set" : need}</span>
          </li>
        ))}
      </ul>
      <p className="text-muted-foreground">Until then, the demo shows a full count with no account.</p>
    </div>
  );
}
