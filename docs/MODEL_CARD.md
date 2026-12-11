# CountOnce-Match model card (template)

Every number below is `TODO: fill from results`. Do not fill from memory or estimates.

## Model details
- Name / version: TODO: fill from results
- Architecture: multi-view attentional matcher (PLAN §10.3)
- Weights hash / release date: TODO: fill from results
- License: TODO: decide

## Intended use
Counting distinct physical objects across overlapping photos or video. Not for safety-critical counting.

## Training data
- Synthetic scenes (CountOnce-Synth): TODO: fill from results
- Real scenes and licenses: TODO: fill from results
- Consented user corrections: TODO: fill from results

## Evaluation (CountOnce-Bench, frozen test split)
| Metric | Value | 95% scene-bootstrap CI |
|---|---|---|
| Count MAE | TODO: fill from results | TODO: fill from results |
| MAPE | TODO: fill from results | TODO: fill from results |
| Association pairwise F1 | TODO: fill from results | TODO: fill from results |
| Interval coverage (nominal 95%) | TODO: fill from results | TODO: fill from results |
| Zero-count false-positive rate | TODO: fill from results | TODO: fill from results |
| Paired diff vs reference method (p) | TODO: fill from results | TODO: fill from results |

## Limitations and failure modes
TODO: fill from results (slices: reflective, repetitive texture, heavy occlusion, low overlap).

## Ethics, privacy and carbon
- Privacy masking and EXIF handling: TODO: describe
- Training compute / emissions: TODO: fill from results

## Third-party model weights and licences (checked 2026-12-10)
Source: the `license:` field in each Hugging Face model card in the local cache
(`~/.cache/huggingface/hub`), and the constants in `countonce/recon/vggt.py` and
`countonce/detect/groundingdino.py`. Re-check upstream before any release.

| Weight | Used for | Licence | Commercial use |
|---|---|---|---|
| `facebook/VGGT-1B` | Camera and depth recovery (default backbone) | CC BY-NC 4.0 (`cc-by-nc-4.0`) | **No. Non-commercial only.** |
| `IDEA-Research/grounding-dino-tiny` | Default open-vocabulary detector | Apache-2.0 | Yes |
| `IDEA-Research/grounding-dino-base` | Cached, not the default | Local card has no licence field; upstream repo is Apache-2.0 (unverified here) | Verify before use |

Consequence: any CountOnce run that uses the default VGGT-1B backbone is limited to non-commercial
use (research, teaching, demos). This is stated on `/about` and in the README. The CountOnce code is
separate from the weights. The Apache-2.0 detector does not lift the VGGT restriction. A commercial
deployment needs a differently licensed reconstruction backbone (for example COLMAP, `--backbone colmap`)
or a commercial licence from the VGGT authors; not evaluated here.
