# One continuous raster kept the answers but moved some cuts

[Plan](protocol.md) · [Camera](../../../equisymbol/ribbon.py) · [Measurements](training.json) · [Recount](recount.json) · [Proof](https://github.com/lachlanchen/ImagizedLanguageModel/blob/aad7bee5/references/ribbon.md)

Keep the [existing reader](../page-flow/). Packing every line into one raster preserved all 64 selected answers, including the original answer pixels and proposed spellings. On seven JPEG pages other glyph boundaries moved. No displayed class changed. The prospective check on complete fields failed before any held calls.

| First 32 training pages | Equal answers | Equal cuts | Earlier mean (ms) | Packed mean (ms) | Earlier median (ms) | Packed median (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Clean PNG | 32 | 32 | 4.519 | 4.283 | 4.093 | 3.448 |
| Resized JPEG | 32 | 25 | 5.367 | 5.289 | 5.079 | 4.361 |

Each view contributed five timed passes per implementation. Both systems ran on one RTX 4090 D, alternated order and repeated their own answers exactly. The sum of request times fell by 5.2% for PNG and 1.5% for JPEG. Maximum absolute differences in the final selected probabilities were 0.0143 and 0.0203. Preparing an additional packed reader on the already loaded model used 91,668,480 device bytes, compared with 48,368,640 for the existing reader. It also uses host staging buffers.

The packed camera leaves two blank columns after each normalized line and resets the intervening column at every subsequent stage. Each location in a line then has exactly the same arguments as it would have at that location in an isolated convolution. This argument assumes deterministic operations on equal inputs. The two implementations have different tensor shapes and use reduced precision. Recorded differences suffice to reject this implementation for exact evidence recovery. They do not identify a particular operation as the sole cause.

The [recount](../../../research/ribbon/recount.py) reads the private timing ledger without loading a model. It checks answer digests, repetitions, sums and medians for 640 timed calls and counts changes in bounding boxes separately from changes in spelling.
