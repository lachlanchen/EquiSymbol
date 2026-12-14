# Reading the strokes helps more than finding the answer

Adding a second visual measurement to a contextual reader raised recognition of historical signs in Chinese passages from **1,935 to 3,428 of 4,531** occurrences. In English the reader recognized **18,833 of 19,213** handwritten letters, up from 18,593. The assistant gained one exact Chinese quotation and lost two English ones. Each reader answered both questions about just one of 76 Chinese articles.

## What changed in the picture?

Across 172 MLQA articles we replaced selected printed letters with individually recorded forms of the same characters. These passages combine genuine images with contemporary text. They are constructed tests of substitutions. A handwritten line, or a passage composed in the historical language, may be harder. The source totals include the article with each of its two questions. The [previous readings](../../) and [separate vote](../) on these inputs were already known.

| Visual input to the trained reader | English letters / 19,213 | Chinese signs / 4,531 | Exact English answers / 192 | Exact Chinese answers / 152 |
|---|---:|---:|---:|---:|
| Context trained with recorded forms | 18,593 | 1,935 | 98 | 26 |
| Separate full stroke vote | 12,794 | 2,944 | 73 | 28 |
| Combined, full stroke table | **18,833** | **3,428** | 96 | 27 |
| Combined, shared stroke table | 18,699 | 3,094 | 93 | 22 |
| Full combination with stroke input and vote disabled at test | 5,441 | 238 | 22 | 18 |

Compared with the context reader, the full model gained 33.63 percentage points in recognition in Chinese (95% paired interval 30.39 to 36.87) and 1.74 points in English (0.75 to 2.98), giving articles equal weight. On the other positions Chinese errors fell from 2,442 to 1,935 and English errors rose from 782 to 908. Readers assigned a proposed spelling at every position. The answer can still carry a sign that the reader misnamed.

The native language selector gained seven Chinese answers and lost six (+0.66 points, −3.95 to +5.26). In English it gained five and lost seven (−1.04 points, −5.21 to +3.12). The [primary test and interface conditions](design.md) failed. The unchanged mixed-print pages yielded 101 and 31 answers for the full model versus 100 and 25 for the context reader. With the Qwen language selector on substituted pages, the full model scored 117 and 34 versus 120 and 34. These results cannot establish that improved letter recognition will lead to better answers. The original reader remains the default.

## Cost of learning when to consult the strokes

The first visual component measures each printed mark. The second measures each mark with a separate stroke network. The contextual layer predicts a different weight for each measurement at each position. In the last reported training block the average full-model weights were 0.755 and 0.776. The stroke term was negative at 2.33% of positions. These coefficients can discount misleading evidence. Their signs and magnitudes distinguish them from probabilities.

Each continuation used the same 181,788,543 labelled positions and 30,081 updates. The 33,790,510 substitutions during training came from EMNIST (27,666,911 exposures), Hanziyuan (2,039,762), EvoBC (3,841,551) and OBIMD (242,286). [Preparing the additional measurements](observations.json) took 65.7 seconds. The [full](fit-dense.json) and [shared](fit-field.json) runs took 478.4 and 476.7 seconds including setup on one RTX 4090 D. The higher peak allocated device memory was 3.53 GiB. These are incremental training costs.

Both contextual networks have 1,402,758 weights (5,614,608 bytes each with the file header). Add 908,352 camera weights, 4,459,520 fixed printed direction values and either 6,739,459 or 1,288,579 stroke weights, for 13,510,089 and 8,059,209 stored values before the answering system. Sharing replaces 5,574,400 learned stroke coordinates with 123,520 and expands them for inference. It leaves the number of classes at 34,840. These counts exclude the alphabet, input segmentation, runtime memory and language model.

The [joint release](freeze.json) preceded [scoring](result.json). An [independent recount](verification.json) checked the choices and their source pixels. All 8,256 returns decoded and re-entered the model as the selected visual intervals. Only a correct interval counts as an answer.
