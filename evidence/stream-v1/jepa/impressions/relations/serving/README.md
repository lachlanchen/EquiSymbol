# How quickly can one GPU assign glyphs to a visual alphabet?

On one GeForce RTX 4090 D, the [64-coordinate reader](../) matched 2,048 prepared images against 20,975 pictured keys in **2.97 ms**. The same search with Qwen3-VL-2B-Instruct vision features took **317.89 ms**. That gives a 107.2-fold throughput ratio for the batched search. For individual calls it was 29.5-fold. Relative to the previous 128-coordinate optical reader, the ratios were 2.76 and 2.36.

These times start with 32 × 32 uint8 masks on the device and end with one device address each. A user with a photographed page must also pay for finding, ordering and cropping each sign, moving the images, and interpreting the resulting stream. Language reasoning and writing are separate tasks. These timings provide no estimate of a chatbot's speed.

## Workloads on the same card

Each cell gives the median elapsed time for **all** requests in the row in milliseconds. The first row runs a sequence of 64 single requests. The other rows use groups of 256 with padding in the last group where necessary. The two shorter tests reuse the start of the base panel. The last two rows together cover all six [print panels](../protocol.md) once.

| Query count | Keys | Width | Previous | Native | Native fp16 | Qwen vision | Qwen ÷ Native |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 20,975 | 1 | 14.64 | 6.19 | 4.38 | 182.78 | 29.51 |
| 2,048 | 20,975 | 256 | 8.18 | 2.97 | 1.68 | 317.89 | 107.15 |
| 6,729 | 20,975 | 256 | 27.07 | 9.44 | 5.31 | 1,067.42 | 113.04 |
| 13,144 | 27,547 | 256 | 51.94 | 18.26 | 10.99 | 2,085.17 | 114.18 |

Each path uses CUDA graphs. Eight synchronized passes rotate the four implementations through all positions twice. All eight reproduce the warm-up addresses. The measurement covers copies into static storage, the model-specific image transformation, encoding, normalization, exhaustive float32 search and copying out the winning indices. It excludes loading, key construction, graph capture and warm-up. Ratios use the unrounded medians. Timings describe one process on one card. They vary with competing work and device conditions.

## Decisions at the measured speed

We used the first scheduled seed of both native readers. The new reader has 124,208 parameters after folding normalization. Its weights occupy 496,832 bytes. The previous reader has 310,224 parameters. Qwen's frozen visual component has 406,957,056 parameters. Its 4,096-coordinate image features use the corresponding gallery mean for centering. This is a specific use of a general pretrained representation as an optical matcher. It lacks a language decoder or a specialist adaptation for this search.

| Correct address | Kaiti | Jason | Liu | Mingti | HanaMinA | Serif TC | All queries |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native | 1,306 | 1,252 | 154 | 2,491 | 6,436 | 6,539 | 18,178 |
| Qwen vision | 1,237 | 598 | 39 | 2,402 | 6,026 | 6,199 | 16,501 |
| Total | 1,326 | 1,549 | 1,326 | 2,528 | 6,572 | 6,572 | 19,873 |

The previous reader gave 18,012 correct. Both float32 readers matched all their respective CPU addresses. Pooled counts give more weight to larger panels. **Native misses 1,172 of 1,326 Liu characters.** The cheaper half-precision encoder changed two addresses on Jason and two on Liu. One correct address was lost. That path misses the [registered](protocol.md) requirement of at least 99.9% agreement on each face, despite its higher throughput.

For the base panel the float32 reference matrices alone require 5,369,600 bytes for Native and 343,654,400 for Qwen. Encoding that gallery took 43.2 and 3,128.7 ms respectively in the single recorded preparation. Across the combined experiment, peak allocated GPU memory was 2,361,593,856 bytes, worker time 53.47 s and the board counter increased by 13.24 kJ. This last measurement includes the other uses of that card during the interval.

[Generation and measurements](../../../../../../research/serve_ilm_relations.py) produced the [time series and array hashes](freeze.json) before [scoring](result.json). An [independent recount](../../../../../../research/recount_ilm_serving.py) reproduced all [87,940 address comparisons and 128 time samples](verification.json) from the 16 arrays and measurement log, including ties, subset denominators and the decision by workload.

For repeated device lookups use [`equisymbol.relations.alphabet`](../../../../../../equisymbol/relations.py) on one reference stream with `device="cuda", fold=True`. Its `lookup(batch=256, graph=True)` accepts a batch of optical masks. Resolve each returned integer through `index.slots` to recover the original reference position. Retain the input pixels when the gallery might be incomplete. The general `align` method returns scores and alternatives and has a different execution cost.
