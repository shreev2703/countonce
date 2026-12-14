---
title: CountOnce replay
emoji: 🍎
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.33.0
app_file: app.py
pinned: false
license: apache-2.0
short_description: Replay of multi-view object counting runs, no GPU
---

# CountOnce: replay of precomputed runs

CountOnce counts static objects from a handful of overlapping photos. It places every detection in
one reconstructed 3D scene, so an object seen in several photos is counted once. **This Space runs
no model.** It replays the committed runs behind the website's 3D workbench: three real FruitNeRF
apple trees (12 photos each) and one synthetic test scene.

For each scene you can:

- switch between **every photo's detections** and **counted once**. In *counted once*, an object
  seen in two or more photos is drawn green with the same `#id` in every photo.
- compare CountOnce with the per-photo baselines (Sum, Max, Median, Tracking) on the same photos
  and detections, against the hand count.
- read the run's `result.json`: settings, warnings, timings and model versions.

**Honest status.** This is a research prototype. On these trees the error against the hand count
is still large, and a simple per-photo baseline is sometimes closer. The Space shows the method
table so you can see that. The benchmark results and the open gate are in the repository's
`docs/REPORT.md` and `docs/GATES.md`.

- Website: coming soon (the app reads `COUNTONCE_PUBLIC_URL` and links it once it is set)
- Code, paper draft and benchmark: https://github.com/shreev2703/countonce

## Build and upload (maintainer)

```bash
python space/build_scenes.py          # copies web/public/demo/* into space/scenes/ (git-ignored)
python space/app.py                   # local check at http://127.0.0.1:7860
# upload the space/ folder (including scenes/) to a Gradio Space; not done yet
```

## Licences

- Code: Apache-2.0 (the repository licence).
- FruitNeRF photos: Lukas Meyer, Andreas Gilson, Ute Schmid, Marc Stamminger, *FruitNeRF*,
  doi:10.5281/zenodo.10869455, CC BY 4.0. The photos were subsampled and downscaled, and detections
  are drawn on them. The attribution is shown under every scene.
- The runs used VGGT-1B (CC BY-NC 4.0, non-commercial) and GroundingDINO-tiny (Apache-2.0). The
  Space ships only their outputs, not the weights.
