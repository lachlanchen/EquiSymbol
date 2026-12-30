# Reading beyond the first passage of a paper

On 1,005 questions about 281 research articles, giving the same local writer five passages in place of one raised answer F1 from 28.68 to 41.96. The largest change came on the 345 questions whose first cited passage was ranked second to fifth. F1 on these rose from 14.5 to 46.5. When the first passage already contained cited evidence, the difference was small (51.1 to 52.1 on 262 questions). When no cited passage appeared in the five, the writer still matched 94 answers exactly. Seeing an answer says little about whether it came from the supplied page.

## How to read the scores

The [native optical index](../scientific-reading/) selected the passages. Root read the first. The six new conditions used the same local pretrained Qwen3-VL 8B writer, decoding through the EquiSymbol glyph channel. In a *picture* condition the writer viewed the question and a sheet of the selected fields. A *reading* used anonymous glyphs proposed by the camera. If any proposed stream could not be recovered as symbols and encoded without further change, or if the prompt was too long, the writer saw the original pictures. The alphabet check cannot detect an already misread character.

The [protocol](protocol.md) fixed selection, generation and scoring before the comparison. These are previously studied [QASPER development articles](https://aclanthology.org/2021.naacl-main.365/). Prior exposure during pretraining is unknown. No generated labels, external judge or answer choices were used. All rows have the same denominator. A complete response must stop naturally with a legible nonempty reply. Exact and F1 use the published alternatives and the earlier English normalization. The two joint columns require at least one field from the **same annotation** as the matched answer. This checks availability of evidence. It cannot verify that the answer follows from it. In the other-paper control the joint score is zero by construction.

| Reader | Complete | Exact | F1 (%) | Joint exact | Joint F1 (%) | Symbol inputs | Median call (s) | Visual sites |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Root, first field | 1004 | 82 | 15.20 | 36 | 7.35 | — | — | — |
| First picture | 991 | 185 | 27.67 | 56 | 11.84 | 0 | 0.854 | 2,394,691 |
| First reading | 999 | 177 | 28.68 | 56 | 12.67 | 946 | 0.140 | 141,027 |
| Five pictures | 971 | 235 | 40.87 | 111 | 25.54 | 0 | 0.939 | 2,409,732 |
| Five readings | 979 | 226 | 41.96 | 117 | 27.69 | 779 | 0.443 | 541,536 |
| Five BM25 readings | 988 | 207 | 36.56 | 89 | 19.71 | 832 | 0.331 | 414,285 |
| Other paper | 996 | 130 | 13.75 | 0 | 0.00 | 785 | 0.237 | 527,264 |

Visual sites count the image positions used by the companion across the whole condition. Median call times cover the writer stage on one RTX 4090 D, after the camera and ranking. They exclude the cost of turning a complete PDF into an index. Benchmarks of opening a document belong to the [installed readers](../reading-installation/).

## Paired changes

Intervals are 95% percentile limits on percentage-point changes from 10,000 resamples of whole papers. The mean weights questions equally. The contrasts share questions.

| Conditions | F1 change | Joint F1 change |
|---|---:|---:|
| Five pictures minus First picture | 13.20 [10.87, 15.54] | 13.70 [11.72, 15.69] |
| Five readings minus Five BM25 readings | 5.40 [3.16, 7.68] | 7.99 [5.84, 10.18] |
| Five readings minus Five pictures | 1.09 [-0.43, 2.58] | 2.15 [1.04, 3.23] |
| Five readings minus Other paper | 28.21 [25.16, 31.28] | 27.69 [25.26, 30.19] |
| Five readings minus Root, first field | 26.76 [23.90, 29.60] | 20.34 [18.08, 22.61] |
| Five readings minus First reading | 13.28 [10.89, 15.69] | 15.02 [12.93, 17.13] |
| First reading minus First picture | 1.02 [-0.34, 2.38] | 0.83 [0.06, 1.60] |

The five-reading route meets the conditions for an optional companion. The five-picture comparison helps locate the gain. Both use the same evidence, and their answer-only interval includes zero. Giving five actual pictures even yields nine more exact answers. Passing recovered symbols cut the visual load on 779 questions and retained all the original pictures on 226. Lower image cost and a gain in joint F1 have more support here than improved synthesis from symbols alone.

The remaining errors matter. On the 146 questions classed as free answers, five readings matched just one exactly. On questions with an annotated abstention, its F1 fell from 78.6 with one reading to 67.7. Giving more passages can make a reader less willing to say that the answer is missing. Keep the ranked original images beside a tentative reply.

## Abstention and copying

An abstention is the normalized reply *unanswerable*. There are 135 questions with an annotated abstention and 870 without one. Mean length counts emitted marks across all questions. A literal match below means the complete stopped reply occurs inside a supplied passage as recovered by the camera. Where a field has no spelling this check can miss a copy, so the last column gives the number of questions with every supplied field readable.

| Writer input | Correct abstentions | False abstentions | Mean length | Literal | Fields readable |
|---|---:|---:|---:|---:|---:|
| First picture | 107 | 479 | 35.5 | 173 | 946 |
| First reading | 97 | 408 | 34.3 | 252 | 946 |
| Five pictures | 87 | 228 | 59.1 | 249 | 779 |
| Five readings | 75 | 181 | 58.0 | 302 | 779 |
| Five BM25 readings | 86 | 224 | 52.8 | 299 | 832 |
| Other paper | 113 | 664 | 21.9 | 126 | 785 |

## Verification

The [source plan](sources.json) binds the intact, displaced and BM25 inputs. The [first](part-0.json), [second](part-1.json) and [third](part-2.json) inference groups took 4,332.7 seconds together across six matched writer conditions, including three starts. Peak allocated memory was 17.65 GiB. The board counter rose by 1.075 MJ over these runs, including other board use. The original Root answers were reused. These totals do not give an energy ratio against a fresh Root run.

The [output check](seal.json) precedes the [reference join](result.json). A [separate calculation](check.json) reproduced the counts and 28 contrasts over 6,030 writer calls. Source images, article content, raw answers and model files stay local. The companion requires the large writer in addition to the native reader.
