# When the reader chooses too much ink

A longer citation can include the right character and still direct a reader to a different word. Adding random marks during training changed what the reader selected but hurt single-character questions. We retain the original pointer. This experiment measures which part of a question a model indicates. No reader received an answer, searched a dictionary or generated a definition.

## A reference with two boundaries

We collected 384 distinct [question titles](admission.md) from Chinese Language and English Language & Usage on the Stack Exchange network. An explicit typographic rule identified a single Han character, a group of two to eight Han characters, or one quoted English expression. See the [source rule and attribution](source.md). These titles can be ambiguous, and a marked expression need not be the complete topic of a question. None entered training. We rendered each complete title twice with Chromium and separately supplied its typed glyph stream. No target boundary was shown.

The [training comparison](training.md) varied two things. During a continuation the model could see simulated printing errors. It could also learn from the frozen parent on the original request. When extra cells appeared we moved the teacher's distribution over intervals with both endpoints. We kept all the student's possible answers in the normalization. The teacher and coordinate map are absent from the deployed architecture.

## A fresh question with three types of target

Each row counts exact matches of all the requested image cells in the selected order, without extra marks. A typed condition has one input per title. For each optical reader we show both photographs per title together. Predict was the [primary reader](protocol.md). The [Context reader](../) had seen additional typography with a local prediction objective. The five columns vary only the question pointer.

| Input | Mark | Views | Target visible | Parent | Clean | Guide | Damage | Transport |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Typed | Han | 128 | 128 | 120 | 123 | 120 | 102 | 105 |
| Typed | Han group | 128 | 128 | 112 | 111 | 112 | 112 | 110 |
| Typed | English | 128 | 128 | 113 | 111 | 112 | 118 | 119 |
| Predict | Han | 256 | 253 | 182 | 166 | 178 | 149 | 151 |
| Predict | Han group | 256 | 254 | 145 | 133 | 143 | 152 | 154 |
| Predict | English | 256 | 94 | 65 | 67 | 65 | 75 | 76 |
| Context | Han | 256 | 255 | 231 | 230 | 232 | 200 | 204 |
| Context | Han group | 256 | 255 | 217 | 213 | 217 | 214 | 217 |
| Context | English | 256 | 178 | 127 | 122 | 126 | 156 | 158 |

Visibility requires an exact contiguous occurrence anywhere in the measured stream. Only 94 English targets survived Predict intact. The pointer selected 65 of them and Transport selected 76. On the single-character questions the number of overlong selections rose from 54 to 93, costing 31 correct responses in aggregate.

| Optical setting | Parent | Clean | Guide | Damage | Transport |
| --- | ---: | ---: | ---: | ---: | ---: |
| Predict sans | 270 | 270 | 271 | 258 | 257 |
| Predict mono | 122 | 96 | 115 | 118 | 124 |
| Context sans | 295 | 297 | 296 | 287 | 292 |
| Context mono | 280 | 268 | 279 | 283 | 287 |

There are 384 views in each row. The largest descriptive change comes from switching the optical reader on monospaced print. Keeping the original question pointer, this raised the number of correct selections from 122 to 280. The two optical readers also differ in their training budgets and print exposure. This difference cannot isolate the value of a predictive objective.

## Paired effects with the primary eye

| Contrast | Change, percentage points | 95% interval |
| --- | ---: | ---: |
| Transport minus parent | −1.43 | −4.17 to 1.30 |
| Damage minus Clean | +1.30 | −1.56 to 4.17 |
| Guide minus Clean | +2.60 | 1.17 to 4.04 |
| Transport minus Damage | +0.65 | −0.91 to 2.34 |
| Difference between the last two teacher effects, damaged minus clean | −1.95 | −3.91 to 0.00 |

The teacher helped relative to continuing clean training without a teacher. That continuation lost ground to the original parent. Transport finished at 381/768, below the parent at 392/768. Its interval against Damage includes zero. The two renderings of each question share a resampling unit. We used 10,000 draws within strata with equal stratum weights. Uncertainty across fitted seeds, sources, target conventions or previously unseen writing systems is outside these intervals.

## Verification

[Inference records](emissions.json) bind the five checkpoints, both optical readers, screen archive and raw responses. The [paired results](fresh.json) retain both settings and all three strata. [Single-core replay](cpu.json) matched all 9,600 intervals and output fingerprints. Reconstructing every interval by counting the multiplicity of each title within each draw reproduced all 60 confidence intervals within 1.2 × 10⁻¹⁶. With a prepared question tape, median CPU selection time was 3.42 ms for the parent and 3.43 ms for Transport. This excludes segmentation, readout and answer generation.
