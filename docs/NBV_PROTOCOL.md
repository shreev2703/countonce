# A7 next-best-view simulation: frozen protocol

Written before the run (D6). Nothing below is changed after seeing results; deviations go in
`docs/DEVIATIONS.md`.

**Question.** Given k0 = 3 photos of a SparseCount-Synth scene, does choosing each next photo with
`countonce.nbv` (guided) give a lower count error than a random next photo, for k = 3..8?

**Data.** SparseCount-Synth `val` + `test` scenes from `configs/sparsecount/manifest.csv` (147
scenes). Scenes are rebuilt from (cell, seed) with `synth.sparsecount.build_scene`; the dataset's
own camera arc supplies the starting views and its look-at point, FOV and capture radius.

**Seeds.** 0, 1, 2. Seed s fixes: the starting views (arc indices s, s+1, s+2 of the 6-view arc),
the detection noise stream, and the random policy's choices. Guided and random share starts and
noise-stream seeds.

**Candidates.** 12 azimuths x {level, +25 deg, -20 deg} elevation (clipped to [5, 80] deg) at the
mean radius of the starting cameras, looking at the scene look-at point; 36 per step; a chosen
candidate is not offered again.

**Detections (oracle plus noise).** The next view is rendered with the CPU ray-caster
(`render_view`, no shadows). A target is detected if >= 4 of its pixels are visible (true instance
ids), then with probability p_det = 0.9. The estimated position is the true centre plus Gaussian
noise, sigma = 0.05 x scene extent, averaged over detections. Association is oracle (instance ids).
No false positives. Fixed scene clutter (occluder boxes) is NOT known to the guide: it only sees
what its own detections report.

**Guide.** Per-object uncertainty from A6 (`object_uncertainty`: 1 if seen once, else
0.8 x (1 - tri_angle/30 deg), floor 0.05). Score = sum over objects of p_det x visibility x
uncertainty reduction. Visibility uses the *estimated* object positions as soft occluder spheres of
radius rho = 0.35 x the median nearest-neighbour distance of estimated objects. Ties go to the
first candidate. Only objects already detected can attract the guide; unseen objects are invisible
to it by construction (the main limitation).

**Count estimators (two, both frozen).**
- *coverage*: count = number of distinct objects detected in >= 1 view. Parameter-free.
- *triangulation-aware* (stylised, parameters invented, not fitted to v4): each detected object is
  counted with probability 0.6 if seen once, 0.85 if seen >= 2 times with triangulation angle
  < 5 deg, 0.97 otherwise (Bernoulli draws from the seed's stream).

**Metric.** Per scene: |count - truth| / truth, averaged over the 3 seeds, at each k. Headline =
mean over scenes with a 95% scene-bootstrap CI (10,000 resamples, scenes are the unit) and the
paired difference guided - random with its paired bootstrap CI. Primary estimator: coverage at
k = 5 (two added views); everything else is secondary. Per-domain breakdown reported.

**Success rule.** Guided "helps" if the paired CI for guided - random is entirely below 0 on the
primary cell. Otherwise reported as no demonstrated benefit. Either result goes in REPORT.

**Caveats declared up front.** Oracle association, 96 px renders, one arc, stylised estimator;
this tests the viewpoint heuristic, not the full pipeline, and is not evidence about real photos.
