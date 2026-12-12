# CountOnce capture guide (print one page)

Goal: 20–30 independent static scenes, each shot as **unordered photos** with a hand-counted truth.
Scene list: `configs/capture_scenes.template.yaml` (≥ 3 zero-target scenes).

## Showcase domains
Cover all seven over the 20-30 scenes (see `configs/capture_scenes.template.yaml`). One noun per scene.

| Domain | Example prompt | Walk-around tip | Watch out for |
|---|---|---|---|
| Retail shelf stock | `cereal box` | Short arc in front of the bay, two heights | Reflections on glass, facings that look identical |
| Warehouse boxes / pallets | `carton` | Full loop around the pallet, one high shot | Stacks hidden from every angle (not counted) |
| Nursery plants / pots | `potted plant` | Walk the row, step back for the next | Overlapping foliage, similar-looking pots |
| Fruit on trees | `apple` | Full circle at about 2 m, shoot up and level | Wind (moving fruit), fruit hidden by leaves |
| Chairs / furniture in a room | `chair` | Stand in each corner and shoot across | Mirrors, people walking through |
| Bikes in racks | `bicycle` | Arc from both ends of the rack | Bikes leaving mid-capture |
| Small parts on a table | `screw` | Slow arc at about 40 cm, avoid shadows | Parts too small in frame, glare |

Moving things (people, animals, traffic) are out of scope: do not shoot them.

## What to shoot
- A **static** scene: nothing moves, nothing is added or removed between photos.
- One physical place = one `physical_scene` id. Reshooting the same place is allowed but shares the id (splits are by place).
- Mix tiers: **easy** (bike racks, chairs, shelf items), **medium** (plants, cones, bins), **hard** (fruit on trees, dense look-alikes, heavy occlusion).
- **Zero-target scenes (≥ 3):** the target is absent. Use an empty place, look-alike distractors (stools for "chair", oranges for "apple") or a prompt for something not there.

## How to shoot
1. Pick the prompt (one noun, e.g. `bicycle`) **before** shooting.
2. Walk a slow arc around the objects; **20 stills** at ~30–50 % overlap between neighbours, 6–10 minimum.
3. Plus an optional 30–60 s video along the same arc (kept outside the scene folder).
4. Keep every object visible in at least two photos where possible; vary height a little.
5. Phone defaults: JPEG (not HEIC), no filters, no portrait mode, no digital zoom, flash off, exposure locked.
6. Note lighting and problems (glare, motion blur) in `notes`.

## Ground-truth definition (fixed)
`count` = number of target objects **visible in at least one submitted photo**. Objects fully hidden in every photo do not count. The count is made **from the photos, not from the physical scene**. `gt.json` stores this definition.

## Hand-count procedure
1. Person A counts the submitted photos alone: list each object once across all photos (sketch or tally by landmark). Write the number down. Do not look at any model output.
2. Person B repeats independently (same person, a day later, if alone).
3. Equal → that is the count. Different → a third count; two of three must agree. All three different → recount together and write down why.
4. Zero-target: both counts are 0; confirm no look-alike is a target.
5. Record the counts: `hand_counts: [A, B]` (or `[A, B, C]`).

## Ingest
```bash
python scripts/ingest_captures.py --scene-list configs/capture_scenes.yaml \
    --src <phone folder> --scene-id <id> --counts A B [C]
```
Creates `data/scenes/<id>/{images/, gt.json}`: photos re-encoded as `img_000.jpg`…, **EXIF/GPS stripped**, orientation applied, long side ≤ 2048 px, original filenames dropped. Export HEIC as JPEG first. Faces and licence plates in frame: retake or crop before ingest.
Each `gt.json` also records `domain` (one of the seven showcase domains; from the scene list or `--domain`) and `zero_target`.

## After the capture day: freeze, run, decide (A13)
```bash
python scripts/capture_splits.py freeze   # ONCE, before any tuning: configs/capture_splits.json + split in each gt.json
python scripts/capture_splits.py verify   # any time: fails if a scene moved or was added after the freeze
python scripts/capture_splits.py gate --predictions <csv> --error-target <pct>
```
Splits are by physical scene, stratified by domain (60% test / 20% val / 20% train, seeded hash, so reruns agree). Tune only on train+val; never touch test. `gate` prints the G-C checks (>= 25 scenes, >= 4 domains, >= 3 zero-target) and, from a `scene_id,method,pred[,low,high]` CSV, test-split MAPE, within-10%, false count on zero-target scenes and range coverage per method, plus whether MAPE meets the owner's error target from `docs/INTERVIEWS.md`. Own scenes load into the SparseCount registry automatically (`bench.sparsecount.loaders.load_own`), so the existing method runners and `python -m bench.sparsecount.evaluate` cover them.

## Using the guided capture app (B4)
Applies once the capture PWA (`app/`) exists; until then, use the manual steps above. Nothing here
is built yet.
1. Open the app on your phone and add it to your home screen (iOS Safari or Android Chrome).
2. Type what to count (for example `chair`), or draw one box around a single example on the first photo.
3. Walk the arc. The coverage ring fills as you cover the scene; the app warns about blur or bad exposure.
4. Follow the one-line hint (for example "step about 1 m to your left and aim slightly up") when it appears.
5. Watch the live count; tap **Done** for the result page. Photos taken offline are queued and sent later.
6. If you hand-count the scene yourself, do it from the photos before looking at the app's count, as in the procedure above.
