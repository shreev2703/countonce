# Architecture notes

Short notes on the extension points of the pipeline (`countonce/pipeline.py`: ingest -> detect -> recon -> lift ->
associate -> count). For a critical read of the code as a whole see [ARCHITECTURE_AUDIT](ARCHITECTURE_AUDIT.md);
results are in [REPORT](REPORT.md).

## Association: geometric by default, learned matcher as a plug-in point

**v1.0 uses geometric matching (`assoc: v4`, `countonce/merge/triangulate.py`); a learned matcher is in progress.**
Nothing in v1.0 depends on it, no shipped config selects it, and `Config().assoc` is unchanged.

`assoc: learned` (`countonce/merge/learned/`) is the slot the learned matcher will fill in v1.1. It reuses v4
end to end and swaps exactly one step, the pair cost:

| Step | v4 | `assoc: learned` |
|---|---|---|
| Candidate pairs | boxes from two different photos whose centres pass the epipolar gate (`v4_epi_thr`, plus the depth pre-gate when on), capped at `max_cands` | same candidates |
| Pair score | epipolar distance + DINOv2 dissimilarity + third-view support | `score_pairs(pairs)` probability, cost `1 - p`; pairs below `learned_matcher.threshold` dropped |
| Per view pair | Hungarian, one-to-one | same |
| Tracks | union-find, cheapest edge first; refuse two boxes of one photo (`cannot_link`) or a union that does not triangulate | unchanged (`V4Associator._join`) |
| Then | track merge, absorb, single-view depth fallback | unchanged |

### The `score_pairs` contract

`countonce/merge/learned/score.py` defines it; today it raises `NotImplementedError`.

```python
def score_pairs(pairs: Sequence[CandidatePair], checkpoint: Path) -> np.ndarray: ...
```

- Called **once per `associate` call** with every candidate pair of every view pair, so a model can batch on the
  GPU. The sensitivity sweep builds an associator per `k`, so expect several calls per run; load the checkpoint
  once and cache it.
- Each `CandidatePair` carries `a` and `b` (`LiftedDetection`: box, mask, score, optional detector feature,
  depth-lifted `xyz` and `size`), `frame_a` / `frame_b` (the photos, or `None` when the caller passed no frames),
  `view_a < view_b` (reconstruction view indices) and `epi_dist` (v4's gate value: symmetric epipolar distance /
  mean box size).
- Pairs always join two **different** photos. One box per photo is enforced afterwards by the union-find, so a
  scorer can never break it, even by returning 1 for everything.
- Returns a float array of shape `(len(pairs),)`, same order, values in `[0, 1]`. A wrong shape, NaN or a value
  out of range raises `ValueError` in `LearnedAssociator._score`.
- Must be a pure function of its inputs, so the count stays independent of photo and detection order.

### Config

```yaml
assoc: learned
learned_matcher:
  checkpoint: path/to/matcher.ckpt   # required; checked before any expensive stage
  threshold: 0.5                     # probability at merge_k
```

All v4 keys that shape candidates and tracks (`v4_epi_thr`, `v4_reproj_thr`, `v4_merge_radius`, `v4_trim_frac`,
`v4_centre`, `cannot_link`, `depth_pregate`) apply unchanged and scale with `k` as in v4. In the sensitivity
sweep the threshold drops as `k` grows (larger `k` merges more), clipped away from 0 and 1 off the default cell.
`v4_sim_weight` and `appearance_model` are ignored: the scorer replaces the appearance term.

### Pivot A usage (once a matcher exists)

Pivot A runs read a pipeline `Config` fragment, so the learned matcher enters as one more method row next to `v4`
and `v6` on the same cached detections and reconstructions: set `assoc: learned` and the `learned_matcher` block
in that method's config, leave every other key at the v4 values of the fold, and tune `threshold` strictly with
leave-one-scene-out, as every other Pivot A hyperparameter. Like any new method it needs a pre-registration in
`docs/REPORT.md` before it is run, and it does not replace v4 as the default unless it passes the gate it was
registered against.

### Tests

`tests/test_learned_matcher_plugin.py` checks the plumbing with fake scorers: YAML keys reach the associator,
one batch per call, an oracle scorer gives exact pure counts, reject-all and accept-all scorers keep one box per
photo, the threshold gates merges, the output contract is enforced, the count does not depend on detection
order, and a full `pipeline.run` counts each object once.
