# Contracts

Shared interfaces between the two lanes (see `docs/MASTER_PROMPT.md` section 4). Neither lane edits
the other's directories; changes here go through the lane that owns the producer and are noted in
the consumer's task file.

| File | Producer | Consumer | Status |
|---|---|---|---|
| `result.schema.json` | engine (`countonce/types.py`) | web, api, mcp | current, `schema_version` 1.2 |
| `openapi.yaml` | `countonce/api/app.py` (generated) | web, mcp, app | current; `python scripts/export_contracts.py` |
| `capture_session.schema.json` | engine + api | app (PWA) | planned, version 0.1 |

`tests/test_contracts.py` fails when `openapi.yaml` is stale or `result.schema.json` disagrees with
`CountResult`.

## Demo `comparison.json` (`comparison/1`)

Optional `marker_photos` (0-based photo indices): photos that show a calibration marker instead of
the subject. Producer: `countonce/export/demo.py` (flags set in `scripts/build_demo.py`); consumer:
web method bar and photo captions, which label those photos. FruitNeRF real trees 1 and 3 open on the
marker (photo 1); tree 2 has none. Detections on marker photos are kept in every count, so the label
is disclosure only.
