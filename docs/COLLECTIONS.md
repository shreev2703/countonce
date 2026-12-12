# Collections (B5)

A **collection** is N spots you cannot all count (trees in an orchard, shelves in a shop, rooms in a house).
Count a sample, and CountOnce estimates the total with an interval. It lives in the capture PWA
(`app/collections.html`, code in `app/src/collections.js`).

Model: `collection -> areas -> spots`. Areas are optional labels (a row, a floor); a spot can have no area.
A spot may carry GPS (optional, only if you tick "Save my location"; a refused or failed fix just means none).

## Offline first

Everything is stored on the device in IndexedDB (`countonce-collections`; memory fallback). Adding areas and spots,
recording results and hand counts all work with no signal. Only **Update total** needs the network
(`POST /collections/total`, the A9 estimator, see `docs/API.md`); offline it says so and keeps your data.

## Counting a spot

Each spot has a **Count** button that opens the capture screen with `?spot=<collection>:<spot>` (the prompt is
prefilled from the collection's label). On **Done** the final count and interval are saved on the spot.

## "Hand-count this spot" (calibration)

Pick a counted spot, enter your own count. That spot becomes a *calibration* spot: the estimator compares your
count with the model's (`ratio = hand / model`) and corrects the total. Calibration spots are kept disjoint from the
*sampled* spots (A9 treats them as independent), so a hand-counted spot no longer contributes to the sample mean.
3 or more calibration spots are best; with one, the ratio uncertainty comes from the model's interval only.
Assumption inherited from A9: the counted spots are a simple random sample of the collection.

## Export

CSV columns (one row per spot, then a `total` line when a total has been computed):
`collection`, `area`, `spot`, `lat`, `lon`, `gps_accuracy_m`, `model_count`, `low`, `high`, `hand_count`, `role`
(`sampled`, `calibration` or `uncounted`), `job_id`, `updated_at`.
JSON (`format: countonce-collection/1`) is the whole collection document including the saved total.

## Tests

`app/test/units.test.mjs` (store, request body, export), `app/e2e/collections.spec.mjs` (simulated 20-spot
orchard end to end against the real estimator; GPS; offline total; camera round trip).
