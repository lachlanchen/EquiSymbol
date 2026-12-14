# Answering two questions about the same printed page

A model trained to [paint the missing parts of a page](../) can also learn to point. On English articles it recovered **193 of 376** answers from mixed printing. Our language reader recovered 196. The difference was −0.8 percentage points, with a 95% interval of −5.6 to +4.3. This comparison leaves room for a material disadvantage. For Chinese there was a clear gap, **68 of 650** versus 146. Removing the question ink left only three correct English answers and two correct Chinese answers.

[Design](design.md) · [Source check](material.json) · [Largest batch](admission.json) · [Sealed predictions](freeze.json) · [Results](result.json) · [Item ledger](questions.jsonl.gz) · [Five more languages](scripts/)

## Reading and pointing

A fixed camera measures 384 values at each of the supplied cell positions. The reader also has 18 measurements derived from position and exact repeats of image sequences. No letter names go into the question reader. A single distribution covers legal intervals of one to 96 consecutive cells. The output carries both edges and the corresponding original pictures at their original resolution. The task assumes that a short answer is in the passage. It cannot establish that the reader can answer when a question has no support there.

All three fits used the same 67,442 questions from SQuAD and CMRC, the same order, initialization of the new layers and 13,575 updates. Repeated exposure amounted to 433,430 requests and 270,989,925 input positions. Each reader trained 38,059,392 page weights and 1,598,434 question weights, in addition to 908,352 fixed optical parameters. The painter and its name reader are absent. The historical language measurements below used different training and resources. They provide application comparisons.

| Initialization | Peak encoder rate | Fit time, seconds | GPU board, kWh |
|---|---:|---:|---:|
| [Pretrained on pages](fit-pages.json) | 0.0001 | 474.8 | 0.0384 |
| [Random](fit-random.json) | 0.0001 | 472.3 | 0.0382 |
| [Fast random](fit-fast.json) | 0.0005 | 473.7 | 0.0383 |

One RTX 4090 D, 4.49 GiB peak allocated per fit. Measurements exclude the earlier camera training and 3.56-hour, two-board pretraining cost of the first row. Board counters include unrelated card activity. They exclude the rest of the computer.

## Mixed printing

Two [MLQA](https://aclanthology.org/2020.acl-main.653/) questions refer to each passage. Cells show exact individual answers and articles with both right. The same article can count for a maximum of two answers and one pair. We compared the original printed cells with every recorded reference for that question. These panels have been examined before.

| Reader | English answers / pairs | Chinese answers / pairs |
|---|---:|---:|
| Denominators | 376 / 188 | 650 / 325 |
| Pretrained on pages | 193 / 49 | 68 / 4 |
| Random | 103 / 13 | 9 / 0 |
| Fast random | 121 / 26 | 35 / 1 |
| Pretrained with question erased | 3 / 0 | 2 / 0 |
| Earlier [visual selector](../../visual-selection/attention/) | 138 / 25 | 43 / 1 |
| Earlier native language reader | 196 / 48 | 146 / 24 |
| Earlier Qwen partner | 243 / 79 | 150 / 21 |

Compared with fast random initialization, the difference in **both answers right** was +12.23 points in English (paired 95% interval +5.32 to +19.15) and +0.92 in Chinese (−0.31 to +2.46). The latter comparison fails the criterion for transfer in both languages. The corresponding differences for individual questions were +19.15 (+13.03 to +25.27) and +5.08 (+2.46 to +7.69). We used 10,000 resamples of complete articles. These differences and the erasure comparison meet the numerical criteria for testing an optional reader. [Excluding articles with detected pretraining overlap](scripts/sensitivity.json) leaves the decision unchanged.

The score on other renderings was 193 and 72 for typed English and Chinese pages and 197 and 63 for the alternative printing. Across all conditions a separate program recovered the highest scoring span from each array of legal scores. It checked 398,691,480 scores and 275,681 returned cells without a change of address. There were no score ties. Correct positions do not guarantee faithful earlier segmentation of a photograph.

[Network](../../../../radial/stream_visual_quotation.py) · [Training](../../../../research/train_stream_page_quotation.py) · [Generation](../../../../research/emit_stream_page_quotation.py) · [Recount](../../../../research/grade_stream_page_quotation.py)

## Working with an unknown mark

In the [interface check](interface/), 31 of 32 newly inserted marks came back intact. The [English example](interface/solar/answer-000.png) returns “the Moon”. The [Chinese example](interface/river/answer-000.png) illustrates the cost of selecting the entire sentence. The transfer result supports a separate optional reader.
