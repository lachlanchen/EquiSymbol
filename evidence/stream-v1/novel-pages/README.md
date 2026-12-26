# Reading two questions about a new passage

A change to white space improved the same frozen reader on the [BiPaR Chinese monolingual test](https://github.com/sharejing/BiPaR/tree/f6f01ee166871bf8a9b47afeb5f418f48bc61815/Monolingual/ZH). It made both answers correct in **both prints on 30 of 192 passages**, compared with one on the original layouts. The reader gained 30 passages and lost the one it had previously solved. The difference was 15.10 percentage points with a 95% paired interval of 9.90 to 20.31.

The [earlier pass on the 16-passage pilot](../answer-extent/) justified a new test. The [protocol](protocol.md) fixed the comparison before we obtained this test file. The earlier ILM study had used the authors' training and validation releases. Screening yielded two questions with disjoint source spans for each selected passage. We showed the full passage and question in each of two prints. Neither a candidate list nor an answer length was supplied. The reader returned a stream of glyphs. Exact credit requires readable ink, a natural stop and agreement with an annotated answer after white space removal.

| Reader | Square /384 | Proportional /384 | Question right in both /384 | Two right on square /192 | Two right on proportional /192 | All four /192 |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-VL-8B with the original prints | 9 | 139 | 8 | 0 | 24 | 0 |
| [Plane](../reading-rotation/) with the original prints | 15 | 160 | 11 | 1 | 36 | 1 |
| Qwen3-VL-8B with [Flow](../page-phase/) | 167 | 163 | 138 | 34 | 36 | 26 |
| **Plane with Flow** | **186** | **186** | **152** | **41** | **46** | **30** |
| Same, asking for the shortest span | 203 | 194 | 164 | 48 | 48 | 32 |
| Same complete-span request, question erased | 0 | 8 | 0 | 0 | 0 | 0 |
| Same complete-span request, passage erased | 0 | 0 | 0 | 0 | 0 | 0 |

On square print the single change to white space gained 175 individual answers and lost four for Plane, a net 44.53 percentage points [39.32, 49.74]. With no learned rotation the gain was 41.15 points [36.20, 46.09]. Changing the white space also reduced the unchanged reader's capped square-print answers from 150 to one. This points to a problem in how printed marks enter the model. It does not identify its internal cause.

## Decision

* **Spacing transfers.** The lower limit was positive for the all-four comparison with the same adapted reader, as well as for the spacing comparison with the original network (26 gains and zero losses).
* **The full transfer rule failed.** We required at least 48 passages with two exact answers on proportional print. The specified reader reached 46. The shorter instruction reached 48, but was a control. We kept the primary instruction and the failure.
* **The extra effect of the rotation is uncertain on the primary measure.** Adding Plane to Flow gained 15 passages and lost 11. The difference was 2.08 points [−3.12, 7.29]. The interaction of spacing and adaptation was 1.56 points [−4.17, 7.29]. On individual proportional questions the difference between the two respaced readers was 5.99 points [1.04, 10.94]. The individual and joint outcomes answer different questions.

| Work in the original release | Passages | All four with unadapted Flow | All four with Plane and Flow |
|---|---:|---:|---:|
| 哈利·波特 | 45 | 5 | 7 |
| 老人与海 | 7 | 1 | 1 |
| 了不起的盖茨比 | 10 | 2 | 3 |
| 鹿鼎记 | 110 | 15 | 14 |
| 三体 | 19 | 2 | 5 |
| 天龙八部 | 1 | 1 | 0 |

Intervals resample the 192 passages with replacement 10,000 times, keeping both questions and both prints together. They condition on these books. One work supplied 110 passages. Previous exposure to parts of the books, including during Qwen pretraining, cannot be excluded. Exact wording can penalize useful paraphrases. The test measures short answers in print.

## Cost and evidence

The [source screen](reserve.json) included 32,768 course examples and 77,011 earlier fields. The [paired printing](data.json) and [complete output closure](sealed.json) cover 5,376 responses. The [original](write-original.json) and [adapted](write-plane.json) services did different amounts of work. On one RTX 4090 D the two services ran for 990.4 and 819.5 seconds with 256.7 and 224.4 kJ measured for the board. Both peaked below 16.6 GiB allocated. Generating just the 768 respaced responses took 254.9 and 172.3 seconds respectively. Output lengths differed. The second model uses the same 8B body and 81,920 existing fitted rotation coefficients. There was no retraining on these novels.

The [independent count](recount.json) reproduces all 5,376 grades and 54 intervals in the [result](result.json). The [implementation](../../../research/novel_pages/) keeps photographs, response bytes and keys private. Credit for the noncommercial research data goes to [Jing, Xiong and Yan (2019)](https://aclanthology.org/D19-1249/).
