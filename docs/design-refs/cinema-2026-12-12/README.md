# Cinema redesign: QA capture, 2026-12-12

Production build (`next build && next start`), Chromium with SwiftShader WebGL, at 1440x900 and 390x844
(touch, DPR 2), with normal and reduced motion. `report.json` lists overflow, console errors and failed
requests for every shot.

| Shot | What it shows |
| --- | --- |
| `home-000` / `035` / `070` | Hero film at 0%, 35% and 70% of the scroll runway: beats 1, 2 and 3 |
| `home-100-below-hero` | The film dissolving into the metric strip |
| `home-000-*-reduced` | Reduced motion: one static still, headline and both CTAs, no step counter |
| `demo` | Gallery with the dark re-rendered posters |
| `demo-fruitnerf-tree-01` | Proof workbench above the fold (inspector rail open). `-full` is the whole page |
| `research`, `benchmark`, `developers` | Full pages |

When a reduced-motion capture came out byte-identical to the normal one, it was dropped (only the hero
moves).

Results: horizontal overflow 0 on every shot, 0 console errors. There were 0 failed requests apart
from one `blob:` request aborted on the desktop `research` shots. That is the workbench's in-flight blob
being cancelled by navigating away; loading `/research` cold makes no failed requests.

Fixed after the first critique pass:
- The hero cross-fade stopped between two frames (a double exposure at rest). The playhead now eases to a whole frame.
- Workbench framing used min/max bounds, so far outliers shrank the tree. It now uses 2nd–98th percentile bounds and the orbit target is the scene.
- "Low confidence" painted every FruitNeRF object amber: all 156 score under the 0.4 cut, so the colour carried no information. Markers now show merged (emerald) vs seen once (slate).
- The workbench stage ran past the fold at 900px.
- In reduced motion the hero still showed a `01 / 04` counter.
