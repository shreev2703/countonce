# 60-second demo video: shot list

Goal: one honest minute that shows what the workbench does on a real tree, one place it fails, and
where to read more. Record the real workbench at `/demo/fruitnerf-tree-01` (local: `cd web && npm ci
&& npm run dev`). Use no AI-rendered footage except the labelled home-page concept film, and
skip that too if time is short. Numbers on screen come from the committed scene files
(`web/public/demo/fruitnerf-tree-01/`).

**Setup:** 1440 × 900 browser window, 60 fps screen capture, system cursor visible, reduced motion
off. Voice-over is optional; if there is none, burn in the captions below. Credit line on every
real-tree shot: "Photos: Meyer, Gilson, Schmid, Stamminger, FruitNeRF, CC BY 4.0."

| # | Time | Shot | On screen / action | Caption or voice-over |
|---|---|---|---|---|
| 1 | 0:00-0:07 | **Problem** | Three of the tree's photos side by side (from the workbench photo strip). The same apple circled in two of them | "Count apples from 12 photos. Add photos and you start counting the same apple twice." |
| 2 | 0:07-0:20 | **Real tree in the workbench** | `/demo/fruitnerf-tree-01` loads: point cloud, camera frustums, inspector showing **156** apples, **12** photos, **171** found across photos. Slow orbit with the mouse | "CountOnce rebuilds the scene from the photos alone and puts every detection in 3D." |
| 3 | 0:20-0:32 | **Merge toggle** | Click **Every photo's detections**, hold 2 s, then **Counted once**. Open object #10 with the navigator: the kept sightline (4.0 px) and the refused candidate (33 px) | "171 sightings, 156 objects: 15 were the same apple seen again. Every merge and every refusal keeps its evidence." |
| 4 | 0:32-0:45 | **One honest failure** | Scroll to the method bar: hand count **179**, CountOnce **156**, Sum **178**. Then point at a magenta "wrong place (depth error)" marker in 3D | "It's off by 23, and on this tree just adding up per-photo counts lands closer. Depth errors put some apples in the wrong place." |
| 5 | 0:45-0:53 | **Result line** | Plain title card on the film background | "With triangulation, the error at 20 photos fell from 174% to 73% on 9 benchmark trees, but the 'engine works' gate is still not met." |
| 6 | 0:53-1:00 | **Link** | Title card: repository URL; "Website: coming soon" (or `COUNTONCE_PUBLIC_URL` once set) | "Code, data and every number's source: github.com/shreev2703/countonce" |

<!-- shots 2-4: web/public/demo/fruitnerf-tree-01/manifest.json (count 156, gt_count 179, 12 frames), result.json (171 kept, 15 objects seen in two photos), comparison.json (sum 178); shot 3 values are read off the committed workbench screenshot docs/assets/tree1_workbench.png; shot 5: results/pivot_a_v4/before_after.csv (k=20 v2 174.3%, v4 72.9%) and docs/GATES.md "G-A part 1: NOT met" -->

## Rules for the edit

- The demo tree runs **v2** (`result.json` `model_versions.associator`). The 174% to 73% line is the
  v2-to-v4 benchmark result, so caption it as the benchmark, not as this tree.
- Do not cut shot 4. It is the reason the video is credible.
- No music swell over the failure shot, and no counter animation that rolls to a number the scene
  files do not contain.
- Keep the file under 10 MB for LinkedIn and the README (H.264, CRF 23, 1280 wide is enough).
- If the home page is shown at all, keep its `Concept illustration` label in frame.

## After recording

- Put the final cut in `docs/assets/` only if it is under 3 MB; otherwise host it and link it.
- Add a still from shot 3 to the README if it reads better than the current workbench screenshot.
