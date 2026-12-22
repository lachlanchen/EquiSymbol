# A second look that can usually stop before the first crop

[Decision specified in advance](protocol.md) · [Derivation](method.md) · [38 Lean checks](proof.json) · [Score run](score.json) · [Integrity check](seal.json) · [Results](result.json) · [Recount](recount.json) · [Supporting counts](length.json)

**How many crops does a second reader have to see?** An exhaustive spelling check needed 140,736 region evaluations. A stopping rule needed 1,280 for the same 1,584 decisions. The second check took 1.27 seconds in total instead of 48.67. Neither number includes finding the words or writing the original answer.

The extra reader corrected four joint errors and introduced one. The change is too uncertain to justify adding it to the [existing system](../glyph-reentry/). We retain the earlier reader. The stopping result applies when a second spelling check is already wanted.

## What was held fixed

The [original 1,584 TextVQA questions](../printed-address/) refer to 1,349 photographs. A stopped exact answer matched a consensus word with a unique TextOCR location on that image. The writer spelled 1,296 correctly. Each question had the same 96 candidate regions in every new comparison. Location requires at least 0.5 intersection over union with that annotation. Joint credit also requires the original correct spelling. The location is a proxy for the source of the evidence. It cannot establish that these pixels caused the answer.

The map combines detector and question evidence. The earlier system adds similarity between the image of the written answer and the image of each candidate. To compare other signals with different units, imagine four draws with replacement from the map, retaining a best-scoring draw. We calculate the exact distribution of the winning site and take its mode. There are no random requests to the writer. The order tests use this same rule for visual similarity, the auxiliary character head in the visual matcher, edit similarity to [PARSeq](https://arxiv.org/abs/2207.06966) readings and PARSeq's log probability of the writer's spelling. **Recheck** starts with the earlier system's distribution and adds the spelling order.

## All selections

The first two counts cover all questions. The next column counts correctly located regions among the 288 wrong spellings. Unseen means 247 names absent from the local training label list. The [descriptive short column](length.json) uses 544 labels of one to three normalised code points, distinct from the 608 small-height boxes called short in the [original ledger](result.json). Both columns give joint credit. The last requires joint credit on both of two different questions for the same photograph, with disjoint targets.

| Signal | Located | Joint | Located despite error | Unseen | Short | Both /159 |
|---|---:|---:|---:|---:|---:|---:|
| Map | 1,279 | 1,106 | 173 | 154 | 384 | 77 |
| Map + visual logits | 1,316 | 1,190 | 126 | 170 | 413 | 86 |
| Auxiliary classes | 1,317 | 1,159 | 158 | 162 | 402 | 83 |
| PARSeq edit | 1,325 | 1,162 | 163 | 165 | 403 | 82 |
| Visual order | 1,316 | 1,163 | 153 | 165 | 402 | 83 |
| PARSeq spelling order | 1,326 | 1,169 | 157 | 165 | 404 | 84 |
| Visual order, exchanged | 1,137 | 989 | 148 | 142 | 350 | 65 |
| Class score alone | 1,175 | 1,115 | 60 | 152 | 387 | 84 |
| Edit score alone | 1,298 | 1,190 | 108 | 171 | 409 | 87 |
| Visual score alone | 1,194 | 1,135 | 59 | 157 | 393 | 82 |
| Spelling score alone | 1,290 | 1,185 | 105 | 169 | 410 | 87 |
| Map + class log probability | 1,261 | 1,170 | 91 | 162 | 410 | 88 |
| Map + PARSeq log probability | 1,315 | 1,192 | 123 | 168 | 412 | 86 |
| Recheck | 1,316 | 1,193 | 123 | 170 | 414 | 86 |
| Recheck, exchanged at second stage | 1,305 | 1,188 | 117 | 167 | 413 | 86 |

The visual order beat the auxiliary class order by four joint successes, edit order by one and lost six against spelling order. None passed both lower bounds. The direct edit score alone matched the earlier 1,190. The [external weights](https://github.com/baudm/parseq/tree/1902db043c029a7e03a3818c616c06600af574be) have 23,832,671 parameters. TextOCR appears in the project's training sources. Exposure of the recogniser to earlier source material is unresolved. Its standard decoder reached end on 151,969 of 152,064 regions. Every region remained eligible.

Recheck gained five locations and lost five against the earlier reader. For joint answers the four gains and one loss gave +0.19 percentage points (paired 95% interval −0.06 to +0.50). Against simply adding PARSeq log probability to the map, it gained seven and lost six (−0.38 to +0.51 points). The same 10,000 resamples of whole photographs cover all questions and time differences. See [every transition and interval](result.json). A joint gain against the map alone includes gains already made by the visual matcher.

## Computation at fixed decisions

The bound compares a proposed winner with each possible rival under the least favourable placement of every unread score. It uses integer masses and accounts for equal scores. It does not certify correctness against human annotations. The [method](method.md) states the arithmetic assumptions.

| Spelling check | Region evaluations | Total | Mean per question | Median | 95th percentile |
|---|---:|---:|---:|---:|---:|
| All at once | 140,736 | 48.67 s | 30.72 ms | 31.93 ms | 38.56 ms |
| All in groups of eight | 140,736 | 103.33 s | 65.24 ms | 68.30 ms | 90.60 ms |
| Stop when certain | 1,280 | 1.27 s | 0.80 ms | 0.13 ms | 6.01 ms |

Of 1,584 replies, 118 lacked a legal spelling variant and required no extra image evaluation under either procedure. On the 1,466 supported replies, 1,348 were decided without running the recogniser and 118 required additional evidence. Those 118 used 8 to 56 crops each. On these harder cases alone, elapsed time fell from 3.88 to 1.06 seconds. On the complete set the reduction was **109.95-fold in region evaluations and 38.31-fold in time**. Mean paired saving was 29.92 ms (95% interval 29.28 to 30.67). The implementation reads in groups of eight and checks the bound before the first group. Identical group shapes gave identical scores on every visited region. The single-batch calculation changed at least one visited score on 118 questions, but preserved every winning index. All returned regions and the 26,928 condition records were checked.

Times start from decoded images, known proposals and the two prior score vectors, include preparation of requested crops, recognition, comparisons and CUDA synchronisation, and end at the address. Order alternated by request. The 8.80-billion-parameter reader has already run. Writing, the existing visual search and exporting the final answer are excluded. The full comparison, including controls and all three executions, took 318.3 seconds (309.9 CPU seconds, one core) and recorded 81.81 kJ for the whole board during its 305.5-second device interval on one RTX 4090 D. No per-condition energy or complete-system speed ratio was measured.
