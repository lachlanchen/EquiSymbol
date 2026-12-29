# A better page selector cannot supply a missing answer

A reader that cuts one passage out of each search result can miss a question twice. The right passage may never enter the list, or the system may choose another passage. On 1,024 Chinese web questions, a reference appeared somewhere on the supplied pages 151 times. Reading each page separately with Transfer put a correct cut in the list for **eight** questions. Reranking those lists recovered three. Allowing the start and end scores to compete across windows with [Navigate](../reading-navigation/) recovered 44 with the same input. Even a perfect second choice among Transfer's proposals would leave a gap of 36.

## Whole questions

We [fixed the comparison](protocol.md) before learning. The two development panels come from DuReader 2. The new panel excludes matches to the recorded training and earlier question pools under the [image and text checks](reserve.json). The second repeats a previous comparison. Other historical exposure remains possible. Each score below uses all 1,024 questions and matches the first reference by ink. Ordered F1 gives credit for a shared subsequence.

| Selection | New exact | F1 | Repeated exact | F1 |
|---|---:|---:|---:|---:|
| Learned probability of a correct cut | 3 | 0.165 | 5 | 0.169 |
| Same rule, exchanged question | 2 | 0.101 | 0 | 0.082 |
| Largest raw interval | 3 | 0.147 | 4 | 0.133 |
| Highest within-page probability | 3 | 0.116 | 4 | 0.117 |
| Question overlap | 4 | 0.130 | 1 | 0.102 |
| Navigate | 44 | 0.301 | 46 | 0.310 |

There were 22,450 and 28,768 windows. On the new panel the learned selector lost 42 exact answers to Navigate and gained one, a change of −4.0 percentage points (paired 95% interval −5.3 to −2.8). Allowing other recorded answers gave six successes against 61. On the repeated panel 165 questions had the first reference available and 11 had a correct proposal. In the training holdout of 13,647 questions **no threshold** kept at least 30 answers with half correct. The proposed confidence rule would return nothing. Its accuracy among returned answers is undefined.

## Two questions about one article

We hid each of 96 previously studied CMRC 2018 development articles among seven close alternatives selected by visual overlap. All claims here require the correct article and an acceptable location in that article. The exchange changes the question within the same article. These are directed choices with the answer pages present.

| Method | Correct locations / 192 | Both / 96 |
|---|---:|---:|
| Article supplied | 135 | 51 |
| Learned selector | 87 | 23 |
| Same rule, exchanged question | 0 | 0 |
| Largest raw interval | 123 | 43 |
| Highest within-page probability | 73 | 11 |
| Question overlap | 127 | 45 |
| Navigate | 6 | 0 |

The learned selector gained two complete articles over raw interval scores and lost 22 (−20.8 percentage points, −30.2 to −12.5). Reading a single article through the selector reproduced the original results. The same language reader can locate answers within articles, while its learned comparison between articles transfers poorly. Thus the application retains the existing readers. A useful next change would let a question compete for *several* possible intervals on each page before discarding any entire page.

## Cost and checks

The frozen reader produced [descriptors](features.json) for 542,891 windows of 136,557 DuReader training groups. Only 987 groups had a successful proposal. We restored the original optical basis with its original arithmetic before running the FP32 comparison. An earlier attempt halted at that compatibility check. The retained extraction took 708 s on one RTX 4090 D. With the holdout removed, six passes over 122,910 groups gave 2,886 updates to [1,235,843 additional parameters](fit.json) in 3.74 s of fitting. The [whole evaluation process](write.json) took 249 s. A [separate check](check.json) reproduced all 52,754 proposals, all 13,824 outputs across conditions and 65 intervals from the [sealed material](seal.json). The [full result](result.json) includes the source collections and training-screened subset. Intervals use 10,000 paired resamples of whole questions for the web comparisons and whole articles for paired answers. They describe variation within the selected panels.

For a wrong choice ahead of each of $m$ correct proposals by a probability margin of at least $d$, the sum of squared probability errors on those proposals and the wrong choice is at least $m(1+d)^2/(m+1)$. Minimize $x^2+m(1+d-x)^2$ over the wrong answer's forecast $x$. The [formal argument](../../../research/formal/CrossPage.lean) and [kernel record](kernel.json) cover ties, missing proposals and confidence thresholds. The bound says nothing about questions for which no candidate is right. They account for 1,016 of the 1,024 new web questions.
