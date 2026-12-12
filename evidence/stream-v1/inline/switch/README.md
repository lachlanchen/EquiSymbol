# Choosing a detector from the ink

The [seven-book Latin test](../regions/README.md) favoured a small region predictor. On a prior Chinese layout the same predictor found only 20 of 56 pictures, compared with 41 for the contrast filter. A [143-coefficient logistic model](../../../../radial/stream_script_switch.py) makes that choice from connected components, ink profiles and short displacements. It never sees a filename, a glyph identity or an XML tag. All training and validation pages came from the original synthetic generator.

The model routed 512/512 Chinese and 512/512 English development fragments to the expected detector. The [live replay](replay.json) checked every decision and output on 1,130 earlier layouts. The median gate took 6.0 ms on one CPU core. The three detector weight files together take 1,143,904 bytes. Each scan runs only the selected branch.

| Reused view | Fragments | Switch F1 | Regions | Contrast |
|---|---:|---:|---:|---:|
| Seven Latin books, serif | 162 | .845 | .845 | .698 |
| Same paragraphs, sans | 162 | .840 | .840 | .725 |
| Same paragraphs, binary | 162 | .809 | .809 | .574 |
| Chinese, main flow | 90 | .845 | .526 | .845 |
| Chinese, binary | 90 | .324 | .400 | .324 |
| Publisher layout | 142 | .233 | .521 | .233 |

The first four rows and both development checks meet the [registered criteria](plan.md). The latter two illustrate the limit of routing by script. Even a correctly identified script gives little information about the resolution and typography of the drawings. Replaying familiar pages measures integration. A separate [external character test](../../gaiji/README.md) uses Chinese paragraphs from different works.

On the research workstation add `--script 23e4a6c87ee303f703c59d8c0f2fb27dbea4a787c76ef5bb2bbcb5bd6847c0c0` to the [local desk](../../desk/README.md) command in place of the older inline option. The native and assisted paths then use automatic detection on uploaded text images. A chart, tablet or isolated sign can have its own optical path. The unmodified cuts remain downloadable even when a mixed reading is proposed. The gate needs its [fit record](fit.json), the existing inline reader and both private detector checkpoints. No source books are needed for inference.
