#!/usr/bin/env bash
# Deploy the CountOnce web app (web/, Next.js) to Vercel.
#   VERCEL_TOKEN set  -> production deploy (`vercel deploy --prod --yes`)
#   VERCEL_TOKEN unset -> temporary preview, no login (`vercel deploy --temporary`)
# Never pass the token on the command line; the CLI reads VERCEL_TOKEN itself.
set -euo pipefail

cd "$(dirname "$0")/../web"

if ! command -v vercel >/dev/null 2>&1; then
  echo "vercel CLI not found. Install it: npm i -g vercel" >&2
  exit 1
fi

if [ -n "${VERCEL_TOKEN:-}" ]; then
  echo "VERCEL_TOKEN set: production deploy" >&2
  exec vercel deploy --prod --yes
else
  echo "No VERCEL_TOKEN: temporary preview deploy (no login)" >&2
  exec vercel deploy --temporary
fi
