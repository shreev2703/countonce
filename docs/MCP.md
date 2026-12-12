# CountOnce MCP server (Claude Desktop and other MCP clients)

`count_objects` lets an assistant count objects across several photos of one scene, counting each
physical object once, instead of guessing from a glance. The server is a thin client of the public
`/v1` Count API ([API.md](API.md)); the reconstruction runs on the API host, not on your machine.

## Tool

`count_objects(photos, prompt="", exemplar=None, share=False)`

| Argument | Meaning |
|---|---|
| `photos` | Local file paths (JPEG/PNG/WebP), 2 to 32 photos of one scene from different angles. |
| `prompt` | What to count, e.g. `ripe red apples`. |
| `exemplar` | Optional `{"photo_index": 0, "box": [x0, y0, x1, y1]}` (pixels) around one example. Give a prompt, an exemplar, or both. |
| `share` | `true` also creates a public share link. Off by default: anyone holding the link can read the result. |

Returns `ok`, `count`, `range` (`low`, `high`, `level`, `method`), `warnings`, `objects`
(count, single-view and possibly-moving totals, mean confidence, per-photo counts, and up to 50
per-object rows with the least certain first), `job_id`, `result_link` (needs your API key) and
`share_link`. On a mistake it returns `ok: false` with `error.code`, `message`, `tip` and
`retryable` (for example `ERR_DAILY_SPEND_CAP` includes the retry delay), so the model can fix it.

## Claude Desktop setup

1. Install: `pip install 'countonce[mcp]'` (adds the `countonce-mcp` command; needs Python 3.11+).
   Run `which countonce-mcp` (macOS/Linux) or `where countonce-mcp` (Windows) and keep the path.
2. Get an API key and the API URL from your CountOnce deployment (`COUNTONCE_API_URL`,
   `COUNTONCE_API_KEY`). Self-hosting: see [DEPLOY.md](DEPLOY.md). Default caps apply (photos per
   job, per-key rate limit, USD per day).
3. Claude Desktop: Settings, Developer, Edit Config, and merge in
   [`mcp/claude_desktop_config.example.json`](../mcp/claude_desktop_config.example.json):

   ```json
   {
     "mcpServers": {
       "countonce": {
         "command": "countonce-mcp",
         "env": {
           "COUNTONCE_API_URL": "https://YOUR-COUNTONCE-API-HOST",
           "COUNTONCE_API_KEY": "co_live_REPLACE_ME"
         }
       }
     }
   }
   ```

   If Claude Desktop cannot find the command, use the absolute path from step 1 as `command`.
4. Restart Claude Desktop. The tools menu should list `count_objects`.
5. Claude Code instead: `claude mcp add countonce -e COUNTONCE_API_URL=... -e COUNTONCE_API_KEY=... -- countonce-mcp`.
6. Try it: attach no images, give paths. Claude Desktop uploads are not file paths, so save the
   photos in a folder and ask: *"Use countonce to count the ripe apples in ~/orchard/row3_*.jpg,
   and tell me the range and any warnings."*

The key lives only in the config's `env` block. Do not paste it into a chat. Optional:
`COUNTONCE_MCP_TIMEOUT_S` (default 300) is how long the tool waits for the job; a timed-out job
keeps running and its `job_id` stays valid.

Troubleshooting: `ERR_UNAUTHENTICATED` means a wrong key; `cannot reach the CountOnce API` means a
wrong `COUNTONCE_API_URL` or a server that is down; server logs for stdio servers are in Claude
Desktop's `mcp-server-countonce.log`. Standalone launcher: `python mcp/server.py`.

## Recorded demo

[`assets/mcp_demo_transcript.json`](assets/mcp_demo_transcript.json) is a real MCP stdio session
recorded by `scripts/record_mcp_demo.py`: `tools/list`, then a `count_objects` call on four photos,
through `countonce-mcp` into a local `/v1` API. **The backend is the fake worker (count = number of
photos), so the transcript proves the wiring and the response shape, not accuracy.**

## VLM versus tool (protocol, results pending)

Question: for the same photos, does a vision-language model's visual estimate beat the tool?
Protocol (fix it before running): FruitNeRF trees at k = 3, 5, 10 photos (`results/pivot_a_v4/`
scenes, ground truth from the committed GT table); ask the VLM "how many X are in these photos? One
number" with no tool, then the same question with `count_objects` enabled; report MAPE and signed
error per condition with scene-bootstrap CIs, plus the tool's range coverage. Running it needs a
VLM API or a Claude Desktop session and real Modal counts, so no numbers exist yet and none are
claimed here; see the B2 entry in [GATES.md](GATES.md). A screen recording of the live Claude
Desktop run is the other missing artifact.
