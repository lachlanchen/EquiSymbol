# Whole-passage readers

Two [matched fits](learning.md) began from the same visual reader. One learns whether each section contains an answer independently. The other makes the sections compete for a single answer anywhere on the page. It can also assign the entire page to the empty outcome. The [partition proof](partition.md) explains how assigning each starting mark to one section retains all contiguous quotations of up to 96 marks.

## Cost and scope

The [training roster](course.json) contains 162,549 questions, including 43,253 with no answer. A total of 50,721 requests needed more than one section. Each model saw three passes, 487,647 complete requests, 820,701 sections and 676,899,534 marks before padding, including repeated context. The label counts below refer to questions.

| Training collection | Answer | No answer |
|---|---:|---:|
| SQuAD | 53,213 | 27,465 |
| DuReader | 1,061 | 1,409 |
| QuAC | 33,968 | 13,208 |
| CJRC | 31,054 | 1,171 |

Each fit updated 22,185,959 parameters, including 446,211 added to the reader. Together with the fixed front end, each deployed reader has 31,612,127 parameters. The [preflight](preflight.json) preceded both runs. [Local](local.json) and [Joint](joint.json) used the same update plans and took 765.4 and 763.5 seconds respectively for the 26,339 updates on an RTX 4090 D. Whole-board counter differences across the wider measurement windows were 228.4 and 228.0 kJ. These omit earlier learning, page preparation, calibration, evaluation and host power. Each fit used its final step.

## Choosing when to withhold an extract

The [calibration run](calibrate.json) evaluated 4,195 additional training-side questions on their rendered glyph streams. It chooses a cutoff within each language, aiming to preserve at least 90% of the correct unscreened proposals. Each row gives the complete selection population. A withheld answer to an answerable question is a miss.

| Model | Language | Correct proposals before screening | Correct after screening | Correct refusals |
|---|---|---:|---:|---:|
| Local | English | 454/1,733 | 409/1,733 | 496/904 |
| Joint | English | 446/1,733 | 402/1,733 | 558/904 |
| Local | Chinese | 744/1,355 | 700/1,355 | 198/203 |
| Joint | Chinese | 737/1,355 | 694/1,355 | 201/203 |

An easy calibration page can give a misleading picture of performance on other books or print. The [registered evaluation](protocol.md) instead uses separate [documents](reserve.json) and [pictures](pictures.json) with both question types per document. Source passages, private outputs and learned weights stay on the workstation.
