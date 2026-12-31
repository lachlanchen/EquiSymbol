# How much needs to change to quote a long answer?

On 3,809 pictured questions about held-out policies, the reader gave **1,205 exact answers**, including **1,154 at the correct occurrence**. Its original version gave 211 and located 206. Learning a small set of changes let it quote much longer answers. Updating the entire phrase reader still produced 55 more exact answers than the smaller update.

[Study design](protocol.md) · [Training and evaluation code](../../../research/notice_lessons/) · [Local tool](../../../docs/quotation.md) · [Ten propositions in Lean](law.md) · [All results](result.json) · [Independent check](check.json)

## One location and its original marks

We trained the reader to select a continuous answer from a supplied English passage. The camera proposes a glyph stream. The model returns the selected proposal and the very same interval cut from the input. These two copies can differ. All five conditions share the same observed inputs. Each question remains in the denominator, including a failure to read or a refusal.

**Original** is the [earlier bilingual model](../return-value/) with its ordinary mix of answers, calculations and refusals. **Initial** forces its phrase selector to choose a quotation of at most 96 marks, assigning each endpoint to one window. **Small** adds a head for longer answers and learns the selector plus rank-eight changes to twelve blocks. **Limited** uses those same weights but suppresses answers longer than 96 marks. **Full** uses the extended selector and updates the entire phrase reader. The four quotation conditions always choose a span. None of them tests whether the question is answerable.

| 3,809 questions | Exact | Located | F1 per question | F1 per policy | Located per policy | Over 96 |
|---|---:|---:|---:|---:|---:|---:|
| Print · Original | 211 | 206 | 18.13 | 18.43 | 5.41 | 0 |
| Print · Initial | 321 | 312 | 29.04 | 29.62 | 8.69 | 0 |
| Print · Small | 1,205 | 1,154 | 57.30 | 57.86 | 31.89 | 892 |
| Print · Limited | 1,158 | 1,105 | 54.71 | 55.66 | 31.01 | 0 |
| Print · Full | 1,260 | 1,223 | 58.72 | 59.19 | 33.82 | 843 |
| Typed · Original | 209 | 155 | 18.13 | 18.40 | 4.02 | 0 |
| Typed · Initial | 324 | 240 | 29.22 | 29.76 | 6.59 | 0 |
| Typed · Small | 1,219 | 1,050 | 57.48 | 58.31 | 29.04 | 894 |
| Typed · Limited | 1,165 | 989 | 54.93 | 56.20 | 27.63 | 0 |
| Typed · Full | 1,276 | 1,107 | 58.74 | 59.23 | 30.53 | 846 |

The small update passed all six conditions for offering a separate quotation model. Compared with the original reader it gained 39.42 points of policy-average F1. That difference includes forcing an answer. The gain was still 28.24 points over Initial, which had to answer as well. With the same 96-mark limit, Limited gave 1,158 exact answers. Under this screen most of the improvement came from learning where to read.

Counts are out of 3,809 in each medium. Scores are on a 0–100 scale. Each policy receives equal weight in the last two score columns. For exactness and bag-of-words F1, take the best available reference after lowercasing and removing English articles, ASCII punctuation and extra spaces. For a printed answer to count as located, the matching wording and the location must belong to the same reference. Each nonspace crop may cover only one distinct reference centre. We require at least 80% precision and recall. Typed answers must select the annotated interval exactly. A computed answer without a quoted interval earns no location credit.

## New questions and lengthy answers

| Printed questions | N | Policies | Original | Initial | Small | Limited | Full | Small over 96 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| All | 3,809 | 20 | 18.43 | 29.62 | 57.86 | 55.66 | 59.19 | 892 |
| Includes a short reference | 3,312 | 20 | 18.97 | 30.47 | 58.84 | 59.22 | 59.80 | 632 |
| Long only | 497 | 18 | 14.52 | 22.33 | 51.08 | 28.16 | 54.94 | 260 |
| Seen | 2,988 | 20 | 18.65 | 30.01 | 57.98 | 55.74 | 59.78 | 704 |
| Unseen | 821 | 20 | 17.34 | 26.97 | 57.11 | 55.39 | 56.87 | 188 |
| Unseen and long | 100 | 15 | 12.65 | 22.33 | 50.25 | 28.75 | 52.87 | 57 |

These are mean F1 scores with equal weight per represented policy. Long means every accepted answer exceeds 96 marks. Seen means that the entire normalized question was present during this adaptation. The question-wording and length groups overlap. A problem can have both unseen wording and only long references.

The benefit of a longer range depends on the page. On 497 questions with only long references, extending the range recovered 102 exact answers and added 22.93 policy-average F1 points over Limited. That result cleared both length checks. On the other 3,312 questions Small lost 55 exact answers to Limited. A long answer can crowd out a better short reply. On the 821 questions with unseen wording, Small scored 57.11 F1, compared with 57.98 on familiar wording. Only 100 questions combined unseen wording and long references.

| Small minus | F1 | Located exact | Long F1 | Unseen F1 |
|---|---:|---:|---:|---:|
| Original | 39.42 (37.17, 41.77) | 26.48 (23.29, 30.15) | 36.57 (28.40, 45.35) | 39.77 (35.64, 43.73) |
| Initial | 28.24 (26.02, 30.41) | 23.20 (19.92, 26.69) | 28.75 (20.78, 38.12) | 30.14 (24.69, 35.07) |
| Limited | 2.20 (1.61, 2.79) | 0.87 (−0.32, 2.02) | 22.93 (18.75, 27.86) | 1.72 (−1.16, 4.04) |
| Full | −1.34 (−2.36, −0.35) | −1.93 (−3.02, −0.85) | −3.86 (−6.57, −1.18) | 0.24 (−1.23, 1.78) |

The entries are paired differences in percentage points with 95% percentile intervals. Each of the 10,000 paired draws resamples policies after averaging the questions in each policy. We hold the fitted weights fixed. The Limited comparison changes which outputs are available without retraining.

Full improved mean F1 by 1.34 points over Small (0.35 to 2.36). The predeclared tolerance was three points. The smaller update stayed within it, yet lost accuracy and took longer to train. Full used 10.36 kJ of board energy against 10.97 kJ in these single runs. Training used different learning rates for different kinds of weights. A count of parameters cannot by itself explain either the speed or the quality difference.

## What was held out?

The [PolicyQA paper](https://aclanthology.org/2020.findings-emnlp.66/) describes an extractive benchmark based on older privacy notices. From the [pinned release](https://github.com/wasiahmad/PolicyQA/tree/775538bc6d932e9d0dd16975d4373659cf8964fe/data), we took 17,056 training questions in 75 policies and all 3,809 development questions in 20 other policies. The official test file stayed closed. The questions ask about the supplied version of a particular passage. The experiment makes no claims about current practice.

Initially 3,775 of the development questions had matching wording in training. A fixed hash of question spelling withheld 3,686 training questions. We also removed training items with a matching development passage (49, partly overlapping). This left 13,336 typed lessons and 821 development questions with unseen wording, counting repetitions. We printed 128 separately ranked examples. At least one accepted answer appeared intact on 127 of the camera’s proposed pages. We kept those lessons and left the missed one out. All 13,463 examples and 15,661 windows went through three passes in the same order. [Source checks](selection.json) found 0 matching pages and 0 matching questions in the earlier supervised article and calculation courses. They cannot exclude pretraining exposure or equivalent wording.

## Training and loading

| Reader | Trainable | Steps | Fit loop (s) | Board (kJ) | Update (B) | To load (B) | Active entries |
|---|---:|---:|---:|---:|---:|---:|---:|
| Small | 662,374 | 2,544 | 54.87 | 10.97 | 2,659,976 | 137,770,315 | 24,042,751 |
| Full | 21,739,942 | 2,544 | 41.74 | 10.36 | 86,975,376 | 222,085,682 | 24,042,751 |

Each fit used one RTX 4090 D, one CPU core and no process swap. Board energy covers the measured fit process including preparation and restoration on that device. The loop times cover the updates. The [training batches](course.json) took 109.6 s to construct on the CPU. Full learned 32.8 times as many entries. The Small update stores 589,824 low-rank coefficients plus the selector. The additional long-answer terms have 194 parameters. Merging the factors removes the extra layers at inference. The GPU weights stay private with the original training data.

To load counts the [parent](../return-value/) assets and manifests plus the update and fit record, excluding code and system libraries. Active entries count distinct live Torch parameter storage after answering in the ordinary CPU reader, including 590,164 entries derived from the optical model. The original reader has 28,981,024 such entries. The specialized reader drops arithmetic and refusal. [Small measurement](small_deployment.json) · [Full measurement](full_deployment.json)

The [completed evaluation](read.json) used 325.0 s on print and 158.4 s on type for all five conditions together. It shares field computation and reuses open pages and repeated questions. An [early export stopped](reading-restart.md) and a range check then rejected a run before grading. In that [ungraded run](unrestricted-initial.json), Initial exceeded 96 on 773 requests. The reading took 496.9 s. After enforcing the planned limit, all 30,472 actions, positions and answer packets from the four other readers matched exactly across runs. Their probability fields differed in 26,559 cases, by up to 0.000001669. The check for identical probabilities failed. Neither scorer uses that field. There was no retraining. [Packet verification](freeze.json) covered 11,036 distinct packets, including 902,894 crop comparisons with source pixels. The second scorer reproduced 38,090 answer records and 144 intervals.

## Does the answer survive a trip through the application?

The [application check](application.md) compared 6 of 6 initial cases byte for byte with the GPU predictions on both the answer and its source. The same results appeared at two viewport sizes. The [arm, input hashes and timings](delivery.json) also identify a separate fit from 32 original text lessons and one picture. That brief fit checks the command-line training route and has no generalization score.

These two examples use the same new note about the program. They are interface tests. The question and page were both pictures. Open a question to inspect its received and returned strips.

**[Where is the course stored?](examples/note-1-photo/)**

![Answer from the local reader](examples/note-1-photo/answer.png)

[Original marks](examples/note-1-photo/original.png) · [Download the answer](examples/note-1-photo/answer.eqg)

**[What information is sent to an external service?](examples/note-2-photo/)**

![Answer from the local reader](examples/note-2-photo/answer.png)

[Original marks](examples/note-2-photo/original.png) · [Download the answer](examples/note-2-photo/answer.eqg)

The storage question is a miss. The passage specifies the directory, while the machine quoted the sentence about opening pages on this computer. On the second question it retrieved the sentence about sending no training pages to an external service. That sentence covers the training pages only. Typed text, screenshots and glyph packets gave the same proposed strip on each question. The two photographed replies were then used as short pages. A fresh command reproduced all four packets in each second reading. A repeated question can select a shorter part of the new page.

The development set repeats questions and passages. These results apply to choosing a quotation on a supplied passage in one print layout. They give no assurance about finding that passage among many pages, identifying a missing answer, handling a new scan style or interpreting the wording. The [ordinary reader](../../../docs/reading.md) retains its separate choices for refusals and arithmetic.
