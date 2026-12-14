# A faster search for the printed image

The [frequency-based visual readout](../) stores 1,150,844 trained weights compared with 12,820,700 for the dense readout. Until now it saved storage but took longer to return a picture. It evaluated 48,348 possible outputs even when only one could win. We kept the model fixed and used the structure of its addresses to avoid reconstructing every score.

Each shared address has four coordinates. Knowing any two in specified positions identifies at most one image. We first evaluate the 2,048 frequent images that have their own rows. On CPU, when that is insufficient, we enumerate every address with two coordinates among the top choices for their respective fields. The remaining images can have at most one such coordinate. This gives an upper bound on every unexamined score. The search advances until the winner strictly beats that bound. If necessary it evaluates everything. All top ties survive, with the earliest physical address selected. The [order argument](../../../../theory/field-search.json), [CPU code](../../../../../../radial/cpu/stream_field.cpp) and [GPU kernels](../../../../../../radial/stream_field_cuda.py) use the same four-term addition order. The GPU bound kernel tests the first global bound before exhaustive scoring. The fused GPU kernel computes the maximum without testing that bound.

## Does it change the answer?

On each backend **64,000 of 64,000** archived maxima, printed images, tie counts and addresses matched the original exhaustive frequency calculation. This includes hidden positions and positions with visible copies. No natural top tie occurred. Separate fixtures cover ties. Across the three archives the CPU examined averages of 2,050.1, 2,051.2 and 2,083.9 addresses respectively. It needed the full search once. The GPU bound kernel needed the full search on 4,091 positions. This is an implementation result on the [existing cohorts](../tail/). The preserved answers include their original errors.

## Time for 2,048 consecutive pictures

Median milliseconds in five warm alternating runs after one warm-up on each route. Each batch includes reading the proposed raster, computing features, scoring, selecting the winning row and gathering the corresponding pixels. Both models and their common picture bank were resident. The timing excludes the upstream painter, PNG conversion and startup. The dense column uses a separately trained model, so its answers can differ.

| Device | Batch | Dense | Exhaustive frequency | CPU pairs | GPU fused | GPU bound |
|---|---:|---:|---:|---:|---:|---:|
| One CPU core | 128 | 1,216.8 | 1,758.7 | 122.7 | — | — |
| One CPU core | 1 | 16,003.0 | 2,098.8 | 662.2 | — | — |
| RTX 4090 D | 128 | 3.52 | 7.29 | — | 5.24 | 5.25 |
| RTX 4090 D | 1 | 137.07 | 291.59 | — | 240.58 | 237.02 |

For single drawings the CPU search is **3.17 times** as fast as exhaustive frequency scoring and **24.17 times** as fast as the dense control on this machine. At batch 128, the ratios were 14.33 and 9.91. Both GPU searches met the [20% elapsed-time reduction criterion](design.md) against the same weights only at batch 128. Neither beat the dense GPU control. Cutting arithmetic can leave GPU lanes idle. The CPU build cost 0.37 s once per process. The GPU indexes took 0.021 s, followed by 1.37 s for the first fused call and 0.29 s for the first bound call in that order. See the [CPU receipt](cpu.json), [GPU receipt](cuda.json) and [replay](../../../../../../research/measure_stream_field_search.py).

## Using the printer

From the repository root with the released print bank and weights, try the first previously recorded gain.

```sh
python -m radial.print_top \
  evidence/stream-v1/page-encoder/impressions/short/pictures/bc9b9d22fcc5c281d9715168e52cadb798d29f27e089a5cb96a2bd37b4dad439.png \
  --backend pairs --out /tmp/printed-example
```

The original drawing ![drawn](../pictures/bc9b9d22fcc5c281d9715168e52cadb798d29f27e089a5cb96a2bd37b4dad439.png) selects ![printed](../pictures/e24875a3b5095e558580c4314fe5fe267d4f52ced0eb151509f67d8e3064f6a3.png). The CPU call examined 2,048 addresses. The winning score was 18.323 and the upper bound on every unexamined score was 9.546. The [command](../../../../../../radial/print_top.py) retains the input, returns a separate PNG and records scores and bounds. Use a new output directory. Inputs are grayscale PNG rows of 16 × 16 generated marks on white paper. Leave photographs and original copied glyphs untouched. Use the full distribution when a probability is needed.
