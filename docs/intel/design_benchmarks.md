# Design benchmark brief: layout telemetry

Generated 2026-12-12 by `scripts/scout_intel.py design` (headless Chromium, 1440x900, full page, `scripts/scout_layout.cjs`). Numbers are measured from computed styles and bounding boxes; no screenshots were read by a model.

| site | status | page height px | h1 px | body px | type scale (top 6 px sizes) | fonts | nav links | buttons | canvas/video/svg | sections | median section gap px | grid/flex containers | text-column max px | dark bg |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| https://linear.app | 200 | 8819 | 72 | 18 | 72, 44, 32, 24, 19, 18 | Inter Variable, Berkeley Mono | 7 | 34 | 0/0/335 | 11 | 8 | 6 | 736 | False |
| https://distill.pub | 200 | 7939 | 26 | 14 | 26, 17, 16, 14, 12, 10 | -apple-system | 0 | 0 | 0/0/2 | 0 | 0 | 0 | 394 | False |
| https://vgg-t.github.io | 200 | 3922 | 32 | 16 | 32, 24, 20, 16 | Google Sans, Noto Sans | 0 | 0 | 0/6/3 | 5 | 0 | 0 | 1034 | False |
| https://viser.studio | 200 | 8256 | 40 | 13 | 40, 32, 24, 16, 14, 13 | -apple-system, SFMono-Regular | 0 | 3 | 0/1/36 | 8 | 20 | 4 | 736 | False |

## Hero (first viewport)

- **https://linear.app**: 192 words above the fold, 34 CTAs, interactive element: none, largest heading "Built for the future. Available today.", heading/body ratio 4.0.
- **https://distill.pub**: 104 words above the fold, 0 CTAs, interactive element: none, largest heading "Understanding Convolutions on Graphs", heading/body ratio 1.86.
- **https://vgg-t.github.io**: 193 words above the fold, 4 CTAs, interactive element: video, largest heading "VGGT: Visual Geometry Grounded Transformer", heading/body ratio 2.0.
- **https://viser.studio**: 411 words above the fold, 2 CTAs, interactive element: video, largest heading "Viser¶", heading/body ratio 3.08.

## Derived ratios

- **https://linear.app**: type-scale step ratios [1.64, 1.38, 1.33, 1.26, 1.06]; whitespace share of first viewport 80%.
- **https://distill.pub**: type-scale step ratios [1.53, 1.06, 1.14, 1.17, 1.2]; whitespace share of first viewport 75%.
- **https://vgg-t.github.io**: type-scale step ratios [1.33, 1.2, 1.25]; whitespace share of first viewport 65%.
- **https://viser.studio**: type-scale step ratios [1.25, 1.33, 1.5, 1.14, 1.08]; whitespace share of first viewport 50%.
