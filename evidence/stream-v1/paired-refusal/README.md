# When only one question has an answer

Changing how one visual reader decides to withhold an answer gave nine more English passages with both decisions right. It also lost seven correct quotations. That cost prevented release.

## Fitting the decision to withhold

We kept the [Page reader](../answer-address/), its proposal for each glyph sequence and the two original cutoffs. We asked how often the reader could **return a correct answer and decline a different question about the same passage**. We trained on its reserved calibration rows only. The two script predictions may be wrong.

| Predicted script | Questions | Mixed passages | Pairs | Feasible | Cutoff before | Cutoff after | Paired % before | Paired % after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| English | 2,637 | 281 | 4,502 | 1,079 | -1.373049 | 0.183588 | 12.26 | 15.86 |
| Chinese | 1,558 | 51 | 159 | 100 | 3.058155 | 3.703848 | 57.52 | 58.99 |

A pair counted as feasible in the table has a correct proposal scoring higher than the negative proposal. It earns credit for a cutoff strictly above the latter and at most the former. Each mixed passage has equal total weight. We searched the intervals at and above each old cutoff using exact rational counts. Ties retain more of the previous answers. A Lean proof gives the search rule and the monotonicity of accepted replies. An independent calculation at each candidate reproduced the training optimum. The objective does not guarantee a gain on a different page. [Derivation](law.md) · [Proof check](kernel.json) · [Fit](fit.json)

## Same page, different questions

These are the original engineering panels. The fitted rule can withdraw an answer, and retained answers keep every earlier glyph. We applied both cutoffs to the archived proposals, including earlier errors. No answer was corrected. The question-level counts include a refusal when the benchmark requests it.

| Collection | Questions | Specialist | Page | Paired | Paired − Page, pp | Paired − specialist, pp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DROP, type | 9,536 | 6,513 | 6,552 | 6,543 | -0.09 [-0.17, -0.03] | 0.31 [-0.30, 0.92] |
| DROP, images | 383 | 257 | 256 | 255 | -0.26 [-0.79, 0.00] | -0.52 [-3.69, 2.61] |
| QuAC, images | 256 | 112 | 97 | 134 | 14.45 [9.77, 19.14] | 8.59 [3.13, 14.06] |
| CJRC, images | 248 | 185 | 189 | 191 | 0.81 [-1.21, 2.82] | 2.42 [-2.02, 6.45] |

| Pictures | Passages | Rule | Answer correct | Right refusal | Both correct | Intact − displaced on supported, pp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| QuAC | 128 | Specialist | 41 | 71 | 22 | 32.03 [24.22, 40.63] |
| QuAC | 128 | Page | 41 | 56 | 18 | 32.03 [24.22, 40.63] |
| QuAC | 128 | Paired | 34 | 100 | 27 | 26.56 [19.53, 34.38] |
| CJRC | 124 | Specialist | 80 | 105 | 66 | 64.52 [55.65, 72.58] |
| CJRC | 124 | Page | 85 | 104 | 71 | 68.55 [59.68, 76.61] |
| CJRC | 124 | Paired | 83 | 108 | 72 | 66.94 [58.06, 75.00] |

On QuAC the number of passages with both decisions right went from 18 to 27 out of 128, a gain of 7.03 points [0.78, 13.28]. Correct refusals rose from 56 to 100, while correct quotations fell from 41 to 34. On CJRC the reader gained four correct refusals and lost two quotations. On DROP it lost nine typed answers and one pictured answer.

The intervals use 10,000 paired passage draws with the weights fixed. Positive values favour the first member of a difference. On QuAC and CJRC every passage has a supported and an unsupported question. The displaced control keeps the supported question and substitutes another page. We checked 11,310 decisions, including the displaced reads. [Original projections](projection.json) · [Scores and requirements](result.json) · [Independent recount](verification.json)

## Same question, different accounts

In [DuoRC](https://aclanthology.org/P18-1156/) a question about one account of a film can be asked again about another. We retained exactly those unique matches with an answer in one description and an explicit unanswerable label in the other, under the [registered screens](protocol.md). We excluded questions from the [earlier study](../parallel-stories/) and normalized matches to model supervision. 37 of the 38 films appeared in the earlier evaluation. We used 64 questions in all. This is a transfer check on the supplied labels. A label can be imperfect and a meaning need not be expressed verbatim.

| Input | Supported in | Films | Questions | Page answer | Refusal | Both | Paired answer | Refusal | Both | Δ both, pp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| typed | Either | 38 | 64 | 24 | 16 | 6 | 24 | 31 | 11 | 7.81 [1.64, 14.49] |
| typed | SelfRC | 36 | 59 | 22 | 16 | 6 | 22 | 31 | 11 | 8.47 [1.85, 15.63] |
| typed | ParaphraseRC | 3 | 5 | 2 | 0 | 0 | 2 | 0 | 0 | — |
| pictured | Either | 38 | 64 | 23 | 15 | 6 | 21 | 30 | 9 | 4.69 [0.00, 10.29] |
| pictured | SelfRC | 36 | 59 | 21 | 15 | 6 | 20 | 30 | 9 | 5.08 [0.00, 11.11] |
| pictured | ParaphraseRC | 3 | 5 | 2 | 0 | 0 | 1 | 0 | 0 | — |

| View | Rule | Questions with a missing input | Supported refused | Unsupported answered | Both refused |
| --- | ---: | ---: | ---: | ---: | ---: |
| typed | page | 0 | 0 | 48 | 0 |
| typed | paired | 0 | 2 | 33 | 2 |
| pictured | page | 0 | 0 | 49 | 0 |
| pictured | paired | 0 | 6 | 34 | 4 |

An answer must match a supplied alias after normalization. A refusal needs the reader's explicit decision. A missing or unreadable field earns no credit for that side. We reran both models on the same streams and checked 256 held views. Δ compares Paired with Page. We resampled complete films 10,000 times where at least 24 were available. Slices below that threshold have counts only. The two directions have overlapping films.

Picture pairs gave three additional successes, with an interval from 0.00 to 10.29 points. Typed pairs gave five additional successes, a change of 7.81 points [1.64, 14.49]. Most labelled answers occur in the first account. Only five questions have an answer in the second alone. The reader never made both decisions correctly on those five. Neither rule could resolve most questions in both contexts.

[Film selection](survey.json) · [Original requests and costs](responses.json) · [Paired scores](stories.json) · [Source and ink recount](recount.json)

## Use

The English reader kept 82.93% of the earlier correct quotations, below the required 90%. We kept the original specialist settings in the application.

The [registered decision](protocol.md) failed on retention of English quotations. The film study is separate. All stages used one CPU core with swap disabled. Fitting the cutoffs took 20.99 s from saved scores. The film response stage took 353.30 s, including checks of both rules. The largest stage peaked at 4896.3 MiB. The source files, private plots and full outputs stay on the workstation. The public [programs](../../../research/paired_refusal/) and signed ledgers give the collection and scoring procedure.
