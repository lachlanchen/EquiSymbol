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

## Keeping the rest of the interface working

The [earlier inputs](reused.json) include 6,144 photographed questions. Their typed controls reuse the same wording across print settings. Another 2,048 questions ask for one of two names or drawings. The decoder saw only the request stream. It did not see the expected selection. The CPU parent reproduced the archived intervals on both optical readings. The replay shared work for identical tapes, checked 320 uncached calls and took 268 seconds for the five readers together.

| Measure | Requests | Parent | Clean | Guide | Damage | Transport |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Historical typed | 6,144 | 5,934 | 5,924 | 5,922 | 5,886 | 5,906 |
| Historical Predict | 6,144 | 4,589 | 4,522 | 4,575 | 4,486 | 4,509 |
| Historical Context | 6,144 | 5,444 | 5,462 | 5,433 | 5,561 | 5,616 |
| Two competing marks | 2,048 | 2,045 | 2,040 | 2,043 | 2,048 | 2,048 |
| Second Chinese mono, Predict | 256 | 112 | 107 | 112 | 171 | 189 |
| Second Chinese mono, Context | 256 | 116 | 114 | 116 | 172 | 188 |

The last two rows are subsets. They motivated the experiment. Transport reduced overlong selections from 138 to 48 on the targeted Predict images, gaining 77 correct selections. It fell three responses short of the required 192. Four other Predict groups lost more than two percentage points. In the first English Ming test, Transport got 50 correct where the original reader got 109. Changing the optical reader substantially changed the outcome. With Context on those same questions, Transport scored 243 against 244. A fixed rule for a particular script or font would obscure this failure.

## Can the teacher's winning interval survive?

Write $p$ for the parent distribution on a typed question. Embed its positions in an observed question by retaining as many original glyphs as possible, taking the earliest optimal injection. Let $q$ be the student's probabilities on the corresponding intervals, **without** renormalizing. Put $s=\sum q_i$ and $D=\sum_i p_i\log(p_i/q_i)$, using temperature two before the training multiplier. Then

$$
D=D_{\rm KL}(p\parallel q/s)-\log s
   \ \ge\ \sum_i (\sqrt{p_i}-\sqrt{q_i})^2 + 1-s .
$$

Let $a,b$ be the teacher's top two probabilities. If $2D < (\sqrt a-\sqrt b)^2$, the transported leader beats every competing interval, including one that selects an inserted endpoint. The test certifies a **position**. A replacement at that position can carry different ink.

The [numerical check](stability.json) used both stored optical readings and all five CPU pointers on the 384 questions. All eligible leader checks held, including ties as potential failures. Predict produced 424 shorter streams and Context produced 214. The [specified embedding](stability.md) cannot align every original cell in those cases. Of the remaining 344 and 554, respectively, only 23 and 30 actually lengthened.

| Transport, by optical reader | Eligible | Same winning interval | Certified | Certified with a correct teacher and a correct image | Certified with a correct teacher but a wrong image |
| --- | ---: | ---: | ---: | ---: | ---: |
| Predict | 344 | 231 | 168 | 143 | 23 |
| Context | 554 | 463 | 376 | 340 | 32 |

In three of the 23 longer Predict streams the teacher and Transport agreed on the conditional winner, yet an inserted endpoint won when all positions competed. This is an observed consequence of conditioning away the additional positions. Most photographic length changes ran in the other direction. Robustness to missing and merged marks remains open.

