# Finding a passage that depends on the question

A small reader chose a detached one- or two-mark fragment first on 11 of 198 questions about original papers. Removing every additive preference that can be evaluated with the question-to-passage links erased eliminated these 11 choices. It also lost useful evidence. The original search remains available with [the printed lines reader](../printed-lines/).

[Plan](protocol.md) · [Why a tie matters](ties.md) · [Fit](train.json) · [All outputs sealed](seal.json) · [Measurements](result.json) · [Recount](check.json) · [Separation calculation](separation.json) · [Implementation](../../../research/paper_links/)

## What changed

For each passage we score the visual relation to the question twice with the same network. The second call removes the 16 direct measurements that connect the marks in this passage to the question. It keeps measurements such as the context in the preceding passage. Link subtracts this second score from the first, both in training and at use. A passage with no measured link to the question always gets score zero. It can still win against negative scores. A short answer with a direct match can get a high score.

The 4,737 coefficients received 2,064 updates over 24 passes with the original schedule. The whole fitting job took 7.94 seconds. All methods shared the same Lines camera, geometry and Root short reader. The job to read and compare them on 568 pages of 56 PDFs took 573.75 seconds on one RTX 4090 D. It read 12,024 regions and 1,835,092 marks, with 20 lost regions. The study used [QASPER](https://aclanthology.org/2021.naacl-main.365/) development positions 89–144 in [the project order](../paper-on-desk/protocol.md). The article questions already appeared in the [field experiment](../scientific-reading/). The renderings of these entire papers were new to this evaluation.

## From a useful passage to a correct answer

| Choice | Page in five | Passage first | Passage in five | Strict in five | Answer | First and answer |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 140 | 13 | 54 | 16 | 11 | 2 |
| Match | 148 | 30 | 80 | 18 | 9 | 1 |
| Match with length prior | 151 | 33 | 89 | 17 | 8 | 1 |
| Subtract only at use | 141 | 13 | 73 | 12 | 9 | 1 |
| Subtract only in training | 151 | 35 | 89 | 21 | 9 | 1 |
| Link | 151 | 25 | 87 | 19 | 9 | 0 |

Every column keeps all 198 questions. The primary location rule admits partial text alignment on the page, with unique matching pieces and geometric overlap. It mapped evidence on 159 questions in 51 papers. On 152 questions a proposed region met the location criterion. The stricter alignment mapped 49 questions in 30 papers. Answer counts use exact normalized short replies. The last column requires agreement with a single annotation on both the first passage and the answer. None of the nine exact Link replies met that test.

We weighted each paper equally for paired differences and resampled papers 10,000 times. Intervals are two-sided 95% percentile limits. Link recovered 13 first-five hits and lost six against Match, a gain of 2.71 points (−1.64 to 7.06). First-place evidence fell 2.44 points (−5.72 to 0.65). The new reader did use the question. On 192 requests from 50 papers with a different question available for exchange, it placed evidence in five 27.69 points more often with the intended question (20.14 to 35.68). Subtraction at both stages beat subtraction only at use by 8.73 points (1.99 to 15.50). The first-place loss and uncertainty on the primary gain prevent promotion. A control that weighted Match by the number of marks in a region gained 4.80 points on the first-five metric (0.48 to 9.85). Its result is exploratory. The prior could favor long passages under a partial overlap measure.

## What the reader gave up

The [separation test](detached.md) identified 18,095 detached regions among 40,824 available question–region comparisons. All 198 questions had at least five strictly positive scores. No detached region reached the top five. Six questions had evidence only in detached regions. The selector necessarily missed all six. It recovered evidence on 87 of 146 questions with at least one connected supporting passage. Forty-six questions had no eligible site. A zero score for a detached passage offers interpretability at a cost when the right passage shares few visible marks with the question.

## Reading the three reference reports

On a separate CPU run, the [complete application](whole.json) returned 24 of 24 answers from the three already examined PDFs in 183.45 seconds including loading and indexing. The [unaltered key](actual.json) credited 5 short answers against 10 previously, with one gain and six losses. Correct page and answer together fell from 7 to 4. On the first PURO question the title-page numeral gave way to a model name, *Falcon-H1-Deep-1.5B-Base*, taken from page 39. It is the wrong model. On the first earlier success the reader returned *unknown* in place of *96*. A plausible change in wording need not solve the original task.
