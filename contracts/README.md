# Contracts

Shared interfaces between the two lanes (see `docs/MASTER_PROMPT.md` section 4). Neither lane edits
the other's directories; changes here go through the lane that owns the producer and are noted in
the consumer's task file.

| File | Producer | Consumer | Status |
|---|---|---|---|
| `result.schema.json` | engine (`countonce/types.py`) | web, api, mcp | current, `schema_version` 1.1 |
| `openapi.yaml` | `countonce/api/app.py` (generated) | web, mcp, app | current; `python scripts/export_contracts.py` |
| `capture_session.schema.json` | engine + api | app (PWA) | planned, version 0.1 |

`tests/test_contracts.py` fails when `openapi.yaml` is stale or `result.schema.json` disagrees with
`CountResult`.
