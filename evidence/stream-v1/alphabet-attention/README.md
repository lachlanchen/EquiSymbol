# Reading a page without storing its full alphabet distribution

[Method and prior work](protocol.md) · [Tiled reduction](../../../equisymbol/alphabet_tiles.py) · [Training checks](precision.md) · [Frozen run](freeze.json) · [Scores](result.json)

The question determines which letter probabilities the reader needs. A page with 960 positions and 28,534 possible readings per position would need 109,570,560 bytes for a single dense float32 array. We reduced each block of alternatives to a maximum, a winner and two sums, one for normalization and the other for visual features. We recovered the probabilities of individual marks in the question with that same normalizer. This used 16,227,840 bytes for the temporary array. No optical candidate was pruned.

On one RTX 4090 D the streamed calculation took 0.696 s to read and spell 128 answers from clean pages, compared with 1.009 s for the dense calculation. On degraded pages it took 0.617 s against 0.932 s. It passed the registered comparison to the dense version. It missed the required quality and latency relative to the much larger generator.

## Which answers changed?

Both calculations use the [Interaction reader](../reading-transfer/) with [expected visual matches](../visual-uncertainty/). Runs in the table gives that matching rule before further training. Interaction gives the continued model with a single optical choice at each position. The comparison covers previously evaluated passages. Each collection contributes 128 pages with two questions per page. Columns give location hits out of 256 and 1,024, documents with both locations correct, and exact text reconstructions. Qwen3-VL-2B-Instruct returns a string. Its row uses wording for all scores, without a location requirement.

| Page | Method | English news | English reviews | Chinese news | Chinese reviews | All | Both / 512 | Text |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| clean | runs | 152 | 74 | 61 | 24 | 311 | 65 | 284 |
| clean | interaction | 155 | 79 | 67 | 36 | 337 | 73 | 311 |
| clean | dense | 157 | 77 | 67 | 36 | 337 | 75 | 308 |
| clean | streamed | 157 | 76 | 67 | 36 | 336 | 76 | 308 |
| clean | qwen | 136 | 82 | 36 | 15 | 269 | 57 | — |
| jpeg | runs | 156 | 82 | 54 | 25 | 317 | 71 | 288 |
| jpeg | interaction | 151 | 79 | 70 | 36 | 336 | 73 | 306 |
| jpeg | dense | 153 | 80 | 70 | 37 | 340 | 74 | 310 |
| jpeg | streamed | 152 | 81 | 69 | 38 | 340 | 74 | 310 |
| jpeg | qwen | 131 | 80 | 42 | 17 | 270 | 50 | — |

The two executions chose the same cuts on all 1,024 page images. The final replies agreed in location, observed ink, emitted marks and spelling including unresolved cells on 4,041/4,096 calls, counting erased questions. We independently scored both executions. On intact clean questions the streamed implementation gained one and lost two answers, a difference of −0.10 percentage points (95% paired interval −0.49 to 0.20). After compression it gained two and lost two (−0.39 to 0.39). Question erasure reduced streamed hits to 86 and 98. Computation on an average feature is nonlinear and the order of finite precision reductions can change the selected answer. The [training replay](precision.md) records the original inconsistent winning probabilities and the correction before the scored run.

## Full cost

Each pass comprises 128 one-at-a-time queries with complete encoded images and question strings. We measured three warm passes on the same GPU without retaining an earlier view of the page. The interval includes segmentation, the selected visual answer and spelling. Total time per location hit divides elapsed time, including misses, by the number of hits. The generator uses text hits. Time per hit depends on that difference in endpoint.

| Page | Method | Median pass, s | Median query, ms | 95th percentile, ms | ms per hit | Generator / method, pass |
| --- | --- | --- | --- | --- | --- | --- |
| clean | dense | 1.009 | 7.43 | 10.30 | 24.5 | 38.70 |
| clean | streamed | 0.696 | 5.18 | 7.32 | 16.6 | 56.08 |
| clean | qwen | 39.039 | 138.87 | 1087.82 | 1093.4 | 1.00 |
| jpeg | dense | 0.932 | 7.42 | 11.48 | 21.5 | 39.91 |
| jpeg | streamed | 0.617 | 4.71 | 6.62 | 13.6 | 60.25 |
| jpeg | qwen | 37.173 | 136.54 | 1044.74 | 1040.6 | 1.00 |

The streamed path was 1.45 and 1.51 times faster than the dense path on these passes. Its individual median ratios against the generator were 26.79 and 29.01. Long generator responses raise the ratio of pass times. Peak allocated device memory was 541,361,152 and 298,510,848 bytes during the dense and streamed measurements. Both executions shared one fitted system in the process. Each recorded 1,625,292,800 bytes reserved by the allocator. This excludes framework and system memory.

The complete visual system uses 21,156,826 learned parameters against 2,127,532,032 for the generator. The smallest lower confidence limits for spelling relative to the generator were −11.33 and −8.98 percentage points on the two views. Both fell below the allowed −3 points. The ratio of learned parameters is 100.56. Comparable quality at a hundredfold reduction in time remains unproved. This test concerns visual extraction and does not measure translation or unconstrained writing.

The optional reader can use the streamed algorithm for a new question. The [open page experiment](../open-page/protocol.md) separately tests how much the same representation can be reused within a document.
