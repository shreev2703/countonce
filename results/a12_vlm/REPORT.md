# A12: free-tier VLM baseline

Model: `gemini-3.5-flash-lite` (Gemini API free tier). Run date: 2026-12-12. Photos per scene: 6, 10 (evenly spaced, the same frames every method sees; SparseCount-Synth scenes only have 6 views at 96x96). Prompt: `bench/vlm/prompts/count_unique.v1.txt`, one call per scene, no retries on content. Reproduce: `python -m bench.vlm.a12` then `python -m bench.vlm.a12_report`.

| Domain | Scenes | Answered | Refused | Failed | Stated a range | MAPE % | Signed error % |
|---|---:|---:|---:|---:|---:|---:|---:|
| ALL | 73 | 73 | 0 | 0 | 16 | 42.1 | -31.6 |
| fruitnerf:real | 3 | 3 | 0 | 0 | 0 | 56.2 | -56.2 |
| synth:bike_rack | 14 | 14 | 0 | 0 | 0 | 89.3 | -89.3 |
| synth:chairs_room | 14 | 14 | 0 | 0 | 3 | 17.6 | 4.5 |
| synth:fruit_tree | 9 | 9 | 0 | 0 | 6 | 32.6 | -27.0 |
| synth:nursery_pots | 6 | 6 | 0 | 0 | 1 | 61.3 | -54.0 |
| synth:retail_shelf | 11 | 11 | 0 | 0 | 2 | 23.5 | -17.4 |
| synth:small_parts | 8 | 8 | 0 | 0 | 3 | 42.0 | -18.0 |
| synth:warehouse_boxes | 8 | 8 | 0 | 0 | 1 | 19.1 | -5.9 |

MAPE is the mean of |pred - gt| / gt over answered scenes only; signed error is (pred - gt) / gt, negative = undercount. Refusals and failures are not scored as zero. A stated range (e.g. `40-50`) is recorded in `range_low`/`range_high`; the scored prediction is the `ANSWER:` integer (range detection is a regex over the last 300 characters of the reply, so it is approximate). Per-scene rows are in `predictions.csv`. Only one model was run (free tiers only, no paid keys used), so this is a single-VLM floor, not a frontier comparison.
