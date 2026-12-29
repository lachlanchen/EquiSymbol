# Which questions should a visual reader answer?

The reader can show a verbatim line from a page even when the line has nothing to do with the question. We trained it to distinguish two questions about the same page, one with a correctly located answer and one without an answer. On 23,030 previous presentations, changing the cutoff of an earlier classifier gave a higher balanced score than the new objective in every condition. The paired model **failed all three decisions** in the [prospective comparison](protocol.md). It remains available for research only.

## Releasing the selected ink

We fixed the 31,165,916-parameter reader and used four summaries at each of three depths. Each new classifier learned 390,261 parameters in 4,096 updates. Single and Paired started identically. Paired also learned to give the supported question a higher score. A difference cancels any scalar offset common to a page. This makes the training signal insensitive to one kind of shortcut but leaves the release threshold unidentified. See the [derivation and checked proofs](derivation.md).

The representation was unusually lopsided. Of the 83,148 original training examples, we could form pairs on 3,177 distinct English passages but just two Chinese passages. We set cutoffs on a further 658 examples. Both classifiers recovered the language on all 658. The original Separated model used a common cutoff. Recalibrated uses the same Separated score with a different cutoff for each language, selected using Paired's prediction at inference.

| Collection | Present | Absent | Separated | Recalibrated | Single | Paired | Hits kept | Refusals | Both right |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SQuAD clean | 4058 | 4180 | 38.77 | 68.72 | 62.60 | 61.67 | 1986/3054 | 3110 | 1187/3644 |
| SQuAD jpeg | 4058 | 4180 | 39.37 | 68.45 | 62.93 | 61.91 | 1792/3081 | 3330 | 1179/3644 |
| DuReader clean | 460 | 587 | 44.86 | 54.93 | 53.46 | 53.75 | 69/116 | 543 | 1/3 |
| DuReader jpeg | 460 | 587 | 43.79 | 54.68 | 53.57 | 52.93 | 63/114 | 541 | 0/3 |
| M2QA clean | 2676 | 1784 | 34.68 | 51.41 | 52.17 | 51.08 | 253/924 | 1654 | 170/1784 |

The four scores are percentages, equally weighting exact location on positive questions and correct refusal on negative questions. The last three columns describe Paired. Hits kept counts successful locations still visible after screening. Both right counts pairs of questions on the same passage for which both actions were correct. The three Chinese DuReader pairs are descriptive. In clean English, Paired lost 1.62 percentage points on this joint outcome relative to Single (paired 95% interval −2.86 to −0.44). On M2QA it withheld 671 of the 924 already correct locations. No threshold was adjusted on these results.

## A short answer in milliseconds

We timed serial warm calls on the same RTX 4090 D as the [earlier 8B run](../quote-or-silence/). Each language contributed 64 answerable questions and 64 unanswerable ones. These are repeated short printed requests. The measure here counts matching **spelling** after whitespace normalization and correct refusal, each weighted one half. A correct location can still be misspelled.

| Language and model | Correct quotations | Correct refusals | Balanced % | Total seconds |
| --- | ---: | ---: | ---: | ---: |
| English, visual reader with Paired | 35 | 52 | 67.97 | 0.769 |
| English, Qwen3-VL-8B | 33 | 33 | 51.56 | 125.218 |
| Chinese, visual reader with Paired | 13 | 61 | 57.81 | 0.657 |
| Chinese, Qwen3-VL-8B | 23 | 21 | 34.38 | 125.074 |

The elapsed time ratios were 162.9 (95% interval 154.3–172.4) and 190.4 (180.4–201.9). Both passed the 100-fold time and five-point balanced quality comparison. Removing the two Chinese output caps still gave a 184-fold ratio. The Chinese reader lost ten correct answers against the larger model. Most of its advantage came from declining to answer. This rules out an interpretation as a general improvement in question answering.

The small reader received encoded page bytes and the question, ran both new decisions in the same forward pass, and materialized the selected source and working glyph streams. Clocks included GPU synchronization. They excluded model loading, network delivery and writing the archive. The 8B clocks come from the original calls on identical inputs. Each system uses its own decoder. Neither ratio estimates training cost, general chat performance, long document search or speed on unfamiliar layouts.

[Training](fit.json) · [Raw output checks](seal.json) · [Timing, intervals and decisions](result.json) · [Independent recount](check.json) · [Precision notes](precision.md) · [Implementation](../../../research/paired_support/)
