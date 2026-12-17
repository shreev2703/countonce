/** Test helpers: an RSA key pair standing in for Google's `securetoken` keys, and token minting. */
import { createPrivateKey, generateKeyPairSync, sign, type KeyObject } from "node:crypto";

export const PROJECT = "countonce-test";
export const KID = "test-kid-1";

const pair = generateKeyPairSync("rsa", { modulusLength: 2048 });
export const publicKey: KeyObject = pair.publicKey;
export const privateKey: KeyObject = createPrivateKey(pair.privateKey.export({ format: "pem", type: "pkcs8" }));
export const otherKey: KeyObject = generateKeyPairSync("rsa", { modulusLength: 2048 }).privateKey;

/** The JWKS document Google serves, holding our test public key. */
export const jwks = () => ({ keys: [{ ...publicKey.export({ format: "jwk" }), kid: KID, alg: "RS256", use: "sig" }] });

const b64 = (v: unknown) => Buffer.from(JSON.stringify(v)).toString("base64url");

export function claims(nowS: number, over: Record<string, unknown> = {}) {
  return {
    iss: `https://securetoken.google.com/${PROJECT}`,
    aud: PROJECT,
    sub: "firebase-uid-123",
    iat: nowS - 10,
    exp: nowS + 3600,
    auth_time: nowS - 10,
    email: "ada@example.com",
    email_verified: true,
    name: "Ada Lovelace",
    picture: "https://lh3.googleusercontent.com/a/photo",
    firebase: { sign_in_provider: "google.com", identities: { "google.com": ["10987654321"], email: ["ada@example.com"] } },
    ...over,
  };
}

export function mint(payload: object, opts: { key?: KeyObject; kid?: string; alg?: string } = {}) {
  const head = b64({ alg: opts.alg ?? "RS256", kid: opts.kid ?? KID, typ: "JWT" });
  const body = b64(payload);
  const sig = sign("RSA-SHA256", Buffer.from(`${head}.${body}`), opts.key ?? privateKey).toString("base64url");
  return `${head}.${body}.${sig}`;
}
