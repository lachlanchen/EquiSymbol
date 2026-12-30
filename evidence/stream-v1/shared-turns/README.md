# One refusal action across English and Chinese

A reader trained to both answer and decline on five collections kept much of its Chinese performance but lost accuracy on English passages and conversations. Neither fit qualified for use on the desk. Keeping two different kinds of training label did almost as well as combining them.

[Study plan](protocol.md) · [Training and probability](probability.md) · [Source selection](roster.json) · [All results](result.json) · [Independent recount](check.json)

## How the reader can decline

An answer can point to a run of marks on the page or select one of eight short replies learned from the training material. One of those replies means “unknown”. A separate event in the earlier window model means that no interval on the page answers the question. For someone reading the reply, those two events can coincide. A quotation of the same word on the page still has a distinct address.

For **Tagged** we taught the reader which of the two routes each collection used. For **Shared** we taught it the sum of the two probabilities. At prediction time both used the sum. Each saw the same glyphs, the same order and the same 539,966 exposures. Each started from the same weights. The earlier readers used different training schedules. Comparisons with them measure how much performance carries over to a deployed model.

## What the reader returned

Each row reports F1 on a scale of 0 to 100. The English and Chinese retrieval measures give credit for correctly declining on an unanswerable question, or maximum overlap with the references on answerable questions. The two retrieval collections differ in language, subject, answer lengths and treatment of follow-ups. Their scores are custom measures. The CoQA row uses its official leave-one-annotator-out score with missing replies retained. The last row is a separate check from the same CoQA source, with both page and question pictured.

| Original printed pages | Questions | Earlier reader | Earlier F1 | Tagged | Shared |
|---|---:|---|---:|---:|---:|
| [QuAC](https://quac.ai/) English Wikipedia | 1,244 | Joint | 49.52 | 41.48 | 41.97 |
| [CJRC](https://arxiv.org/abs/1912.09156) Chinese case descriptions | 1,152 | Joint | 71.75 | 71.41 | 71.20 |
| [CoQA](https://stanfordnlp.github.io/coqa/) English stories | 7,983 | Words | 74.95 | 54.06 | 54.04 |
| First four turns on 100 stories, photographed questions | 400 | Words | 55.73 | 54.64 | 53.34 |

Shared minus Tagged was +0.49 points [−0.50, 1.47] on QuAC and −0.21 [−0.55, 0.10] on CJRC. These unadjusted 95% intervals resample whole titles or case headings. Shared minus Joint was −7.55 [−9.56, −5.50] on QuAC and −0.55 [−2.19, 1.07] on CJRC. On all CoQA conversations Shared minus Words was −20.90 [−22.26, −19.53]. The comparison on the 100-story subset alone would have missed most of this loss. That subset differs in both the input format and the turns included.

With a different page under the same question, Shared fell to 14.11 on QuAC and 24.38 on CJRC. With the previous question hidden it scored 42.93 on QuAC. Of 175 QuAC questions marked unanswerable, Shared correctly declined 73.7%, up from 68.0% for Joint. Precision fell from 40.2% to 32.3%. On CJRC, overlap on answerable questions improved from 70.5 to 75.4 while recall of 287 unanswerable questions fell from 75.6% to 58.5%. Total F1 can hide that trade-off. The original [answer and refusal reader](../reading-windows/) and [English conversational reader](../turn-memory/) remain separate options.

## Scope and cost

The 180 QuAC titles and 192 CJRC documents belonged to 180 and 123 evaluation groups. The source screen excluded overlapping passages and retained repeated question wordings. Earlier questions and repeated legal headings appear in the [census](roster.json). A legal heading can recur across several cases. Reading a case is a retrieval test. The answers carry no authority as legal advice. No claim extends to general chat.

[Tagged](tagged.json) and [Shared](shared.json) used a single RTX 4090 D in turn. Each fit took 35,835 updates to 22,639,869 trainable parameters in a system counted at 32,066,037, including inherited components. They took 1,075.4 and 1,069.8 seconds and peaked at 8.93 GiB allocated on the device. The training comparison used two complete passes over 107,434 conversational and 162,549 other examples. [Independent verification](check.json) recovered all 49,601 records and 52 intervals. Only aggregate results are public.
