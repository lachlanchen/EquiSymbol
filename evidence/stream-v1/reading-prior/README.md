# When to switch from a passage to a conversation

A stricter threshold for switching readers helped QuAC but hurt CoQA. Across three collections, the change in mean answer F1 was 0.20 points (95% interval −0.30 to 0.73). The application retains an explicit choice of task.

The [question classifier](../question-policy/) observes the current question's marks. It returns one logit for treating the sequence as a conversation. A running average carries this evidence from question to question. A positive decision calls Motion, which takes a previous reading location if available. A negative decision uses Joint. Entering Motion starts without a previous location. The page, a failed input or the first question can reset the sequence.

## Set the cutoff before reading the answers

The [plan](protocol.md) specifies four strata. All 13,490 calibration questions came from training pages withheld from the classifier. The two answer models had access to that course. The criterion uses only the intended reading policy. It ignores whether either model gave the right answer. Misrouting rates and counts are shown below.

| Training stratum | Questions | Errors at zero | % | Pooled errors | % | Group errors | % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CJRC | 1,579 | 0 | 0.00 | 0 | 0.00 | 0 | 0.00 |
| Single questions | 4,247 | 339 | 7.98 | 132 | 3.11 | 129 | 3.04 |
| QuAC | 2,475 | 602 | 24.32 | 217 | 8.77 | 214 | 8.65 |
| CoQA | 5,189 | 163 | 3.14 | 440 | 8.48 | 450 | 8.67 |

The **pooled** rule minimizes total mistakes, then the worst error fraction. The **group** rule reverses these priorities. Both use the smaller absolute threshold then the smaller signed threshold if still tied. The group threshold was 1.190188. Pooled selected 1.171904. The previous cutoff was zero. The [fit](fit.json) took 12.69 s of classifier scoring on one CPU core. Training the earlier readers is a separate cost.

## What changed on the same photographed questions?

The [frozen decisions](decisions.json) cover every original question, including 76 input failures. Displacement moves another sequence's evidence to the recipient. The task label calls Joint for QuAC and CJRC and Motion for CoQA. Page uses the earlier classifier with access to page evidence. The last two columns always use one reader. Scores are answer F1 on a scale of 0 to 100.

| Panel | Questions | Group | Zero | Displaced | Task given | Pooled | Page | Joint | Motion |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| QuAC all | 1,244 | 48.38 | 44.67 | 33.35 | 49.52 | 48.36 | 36.64 | 49.52 | 24.15 |
| QuAC first | 180 | 62.28 | 62.20 | 55.02 | 63.72 | 62.28 | 53.67 | 63.72 | 45.44 |
| QuAC later | 1,064 | 46.03 | 41.71 | 29.68 | 47.12 | 46.01 | 33.76 | 47.12 | 20.55 |
| CJRC all | 1,152 | 71.75 | 71.75 | 71.75 | 71.75 | 71.75 | 71.75 | 71.75 | 64.36 |
| CJRC first | 192 | 88.86 | 88.86 | 88.86 | 88.86 | 88.86 | 88.86 | 88.86 | 87.47 |
| CJRC later | 960 | 68.32 | 68.32 | 68.32 | 68.32 | 68.32 | 68.32 | 68.32 | 59.74 |
| CoQA all | 7,983 | 71.72 | 74.83 | 60.18 | 75.89 | 71.83 | 68.15 | 29.74 | 75.89 |
| CoQA first | 500 | 75.49 | 81.08 | 70.25 | 85.36 | 75.49 | 78.56 | 51.65 | 85.36 |
| CoQA later | 7,483 | 71.46 | 74.41 | 59.51 | 75.25 | 71.58 | 67.46 | 28.27 | 75.25 |

| Group minus | QuAC | CJRC | CoQA | Equal mean |
| --- | ---: | ---: | ---: | ---: |
| Page | 11.74 [9.02, 14.61] | 0.00 [0.00, 0.00] | 3.56 [2.32, 4.80] | 5.10 [4.09, 6.13] |
| Joint | -1.14 [-1.99, -0.42] | 0.00 [0.00, 0.00] | 41.98 [40.52, 43.41] | 13.61 [13.06, 14.15] |
| Motion | 24.23 [21.44, 27.06] | 7.39 [4.77, 10.03] | -4.17 [-5.06, -3.32] | 9.15 [7.80, 10.47] |
| Displaced | 15.03 [12.15, 18.04] | 0.00 [0.00, 0.00] | 11.53 [9.38, 13.68] | 8.86 [7.67, 10.07] |
| Pooled | 0.02 [0.00, 0.06] | 0.00 [0.00, 0.00] | -0.11 [-0.19, -0.05] | -0.03 [-0.06, -0.01] |
| Task given | -1.14 [-1.99, -0.42] | 0.00 [0.00, 0.00] | -4.17 [-5.06, -3.32] | -1.77 [-2.17, -1.39] |
| Zero | 3.71 [2.41, 5.13] | 0.00 [0.00, 0.00] | -3.11 [-3.86, -2.40] | 0.20 [-0.30, 0.73] |

Entries give F1 point differences with 95% percentile intervals. The same 10,000 resamples of articles, case groups or stories are used for paired contrasts within each panel. Equal means give each collection a third of the weight. These questions have appeared in earlier studies. Repeated comparisons here do not estimate accuracy on a new domain.

| Panel | Groups | Readable | Zero errors | Group errors | Entries | Reader effect | State effect |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| QuAC | 180 | 1,244 | 279 | 65 | 36 | −1.09 | −0.05 |
| CJRC | 123 | 1,152 | 0 | 0 | 0 | +0.00 | +0.00 |
| CoQA | 500 | 7,907 | 267 | 818 | 554 | −4.06 | −0.11 |

On readable questions an error here means the task selected differs from the one given. Entries count transitions into Motion including initial calls. The **reader effect** compares the choice with task given using fully available state. The **state effect** measures the further change on starting Motion without a saved reading location. Their sum equals the group rule's difference from task given, including the fixed failures in each denominator.

The group threshold reduced routing mistakes on readable QuAC questions from 279 to 65. On CoQA the count rose from 267 to 818. Neither threshold made a routing mistake on readable Chinese questions. On CoQA, choosing the other reader costs 4.06 points relative to giving the task. Losing the previous location on entry costs another 0.11. These are comparisons at fixed trained weights.

The group rule beats displaced decisions by 8.86 points [7.67, 10.07]. Its difference from giving the task on CoQA has interval [−5.06, −3.32]. This misses the required lower limit of −3 points. Its advantage over the earlier threshold also remains uncertain. The policy can read useful evidence about the task while imposing a cost on the very conversations in which memory helps.

The [result](result.json) records each eligibility condition. The [independent recount](check.json) verified 10,379 decisions and 28 intervals. [Code and release checks](../../../research/reading_prior/) reproduce the analysis with local question images and [saved reader responses](../conditional-reading/switches.md).
