# CountOnce-Match model card (template)

Every number below is `TODO: fill from results`. Do not fill from memory or estimates.

## Model details
- Name / version: TODO: fill from results
- Architecture: multi-view attentional matcher (PLAN §10.3)
- Weights hash / release date: TODO: fill from results
- License: CountOnce code is GPL-3.0-only (`LICENSE`); third-party weights keep their own licences (table below)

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
(`~/.cache/huggingface/hub`), and the constants in `countonce/recon/vggt.py`,
`countonce/detect/groundingdino.py` and `countonce/detect/owlv2.py`. Rows marked "not verified here"
rest on upstream statements, because the local cache carries no card. Re-check upstream before any release.

Only VGGT-1B is non-commercial. GroundingDINO, OWLv2, DINOv2 and SAM 2 are Apache-2.0 as far as checked.
SAM 3 is under Meta's own SAM License (commercial use allowed, with conditions; see "SAM 3 licence terms" below).

Data credit: the real-tree demo photographs come from FruitNeRF (Meyer, Gilson, Schmid, Stamminger),
CC BY 4.0, Zenodo 10.5281/zenodo.10869455. Credit is on `/about` and `/demo`.

| Weight | Used for | Licence | Commercial use |
|---|---|---|---|
| `facebook/VGGT-1B` | Camera and depth recovery (default backbone) | CC BY-NC 4.0 (`cc-by-nc-4.0`) | **No. Non-commercial only.** |
| `IDEA-Research/grounding-dino-tiny` | Default open-vocabulary detector | Apache-2.0 | Yes |
| `IDEA-Research/grounding-dino-base` | Cached, not the default | Local card has no licence field; upstream repo is Apache-2.0 (unverified here) | Verify before use |
| `google/owlv2-base-patch16-ensemble` | Alternative open-vocabulary detector (`detector: owlv2`) | Apache-2.0 per the adapter docstring (`countonce/detect/owlv2.py`); the local cache holds no card, so not verified here | Yes, once confirmed upstream |
| DINOv2 `dinov2_vits14` (`facebookresearch/dinov2` via `torch.hub`) | Appearance embedding for the v2/sync merge (optional, off by default) | Code: Apache-2.0 (`LICENSE` in the local torch hub checkout). Weights: upstream states Apache-2.0 after the 2023 relicence from CC BY-NC; not verified here | Verify the weight licence before use |
| `facebook/sam3` (SAM 3), revision `3c879f39826c281e95690f02c7821c4de09afae7` | Optional detector with instance masks (`detector: sam3`, `countonce/detect/sam3.py`); off by default | **SAM License** (Meta, last updated 2025-11-19; `license: other`, gated). Verified from the `LICENSE` file in the local cache; verbatim copy in `docs/licenses/SAM_LICENSE.txt`. Terms below | Yes (royalty-free, no non-commercial clause), subject to the terms below |
| `facebook/sam2.1-hiera-small` (SAM 2 / 2.1) | Optional per-box masks (`mask_checkpoint`, `sam2` package) | Apache-2.0 upstream; the local cache holds no card, so not verified here | Yes, once confirmed upstream |

Consequence: any CountOnce run that uses the default VGGT-1B backbone is limited to non-commercial
use (research, teaching, demos). This is stated on `/about` and in the README. The CountOnce code (GPL-3.0-only) is
separate from the weights. The Apache-2.0 detector does not lift the VGGT restriction. A commercial
deployment needs a differently licensed reconstruction backbone (for example COLMAP, `--backbone colmap`)
or a commercial licence from the VGGT authors; not evaluated here.

## SAM 3 licence terms (checked 2026-12-14)
Source: `LICENSE` in `facebook/sam3` at revision `3c879f39826c281e95690f02c7821c4de09afae7`
(SAM License, "Last Updated: November 19, 2025"), copied verbatim to `docs/licenses/SAM_LICENSE.txt`.
The weights are gated: access needs the licence accepted on the Hugging Face model page (Meta also
collects the requester's details under its privacy policy) and an authenticated `hf auth login`.
CountOnce code never downloads them unless `detector: sam3` is selected. This is a summary for
this project, not legal advice; the licence text governs.

- **Grant (1.a).** Non-exclusive, worldwide, non-transferable, royalty-free licence to use,
  reproduce, distribute, copy, modify and make derivative works of the SAM Materials (code,
  weights, documentation). There is no non-commercial restriction.
- **Redistribution copy (1.b.i).** Anyone who distributes SAM Materials or a derivative (for
  example the weights inside a Docker or Modal image, a fine-tuned checkpoint, or a mirror) must do
  so under this licence and **ship a copy of the licence** with them. CountOnce does not
  redistribute SAM 3 weights; it loads them from the user's own gated Hugging Face cache. If a
  worker image ever bakes them in, `docs/licenses/SAM_LICENSE.txt` must go with it.
- **Publication acknowledgement (1.b.ii).** Results of research done on, using or in connection
  with SAM 3 that are submitted for publication **must acknowledge the use of SAM Materials**. Any
  `docs/REPORT.md` table, `/research` page or paper (`docs/paper/`) that reports a SAM 3 detector or
  tracking row must say so and cite SAM 3 with the BibTeX below (checked 2026-12-15 against
  arXiv:2511.16719 and the "Citing SAM 3" block in `facebookresearch/sam3`; 38 authors).
- **Prohibited uses (1.b.iii to 1.b.v).** Use must comply with applicable law, including trade
  controls and privacy and data-protection law; no reverse engineering, decompiling or
  discovering the underlying components of the SAM Materials, nor encouraging others to; the
  licensee must not be a target of trade controls; no use, or letting others use, SAM Materials
  for ITAR-controlled activities or end uses prohibited by trade controls, including military or
  warfare, nuclear industries or applications, espionage, or the development or use of guns or
  illegal weapons.
- **Other terms.** Provided "as is" with no warranty (3) and no Meta liability (4). The licensee
  owns its own derivatives (5.a). The licence terminates for anyone who sues Meta claiming the SAM
  Materials infringe their IP, and the licensee indemnifies Meta against third-party claims from
  its use (5.b). Meta may terminate on breach, after which the materials must be deleted (6).
  California law and courts (7). Meta may amend the licence, effective immediately, and continued
  use means acceptance (8): re-check the `LICENSE` file when the pinned revision changes.

### SAM 3 citation

```bibtex
@misc{carion2025sam3segmentconcepts,
  title         = {{SAM} 3: Segment Anything with Concepts},
  author        = {Nicolas Carion and Laura Gustafson and Yuan-Ting Hu and Shoubhik Debnath and
                   Ronghang Hu and Didac Suris and Chaitanya Ryali and Kalyan Vasudev Alwala and
                   Haitham Khedr and Andrew Huang and Jie Lei and Tengyu Ma and Baishan Guo and
                   Arpit Kalla and Markus Marks and Joseph Greer and Meng Wang and Peize Sun and
                   Roman R{\"a}dle and Triantafyllos Afouras and Effrosyni Mavroudi and
                   Katherine Xu and Tsung-Han Wu and Yu Zhou and Liliane Momeni and Rishi Hazra and
                   Shuangrui Ding and Sagar Vaze and Francois Porcher and Feng Li and Siyuan Li and
                   Aishwarya Kamath and Ho Kei Cheng and Piotr Doll{\'a}r and Nikhila Ravi and
                   Kate Saenko and Pengchuan Zhang and Christoph Feichtenhofer},
  year          = {2025},
  eprint        = {2511.16719},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2511.16719}
}
```
