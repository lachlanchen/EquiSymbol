# Which calculation should be returned?

[Plan](protocol.md) · [Prediction record](emit.json) · [Comparison](grade.json) · [Independent count](check.json) · [Formal stopping rule](certificate.md)

On 1,319 pictures of GSM8K test problems, choosing a calculation by agreement raised correct answers from 946 to **1,018**. The change was 5.46 percentage points with a paired 95% interval of 4.09 to 6.82. Requiring all written equalities to hold as well raised the count from 935 to 997. This comparison changes how much work the same model does at inference.

The [earlier writer](../written-numbers/) reads a printed question and commits to one worked answer. We kept its weights. At each of nine copies of the visual prompt, every mark and every decision to end comes from that writer. The first path is greedy. The other eight sample with temperature 0.7 among the 32 strongest legal choices. We use the question's position and the sample index to index the random streams. The reader receives a whole PNG with no answer or location hint.

## Complete answers

| Set | Score | Count | Ordinary | First | Vote | Any | Gained | Lost | Points | Low | High |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GSM8K | Final | 1319 | 946 | 946 | 1018 | 1172 | 83 | 11 | 5.46 | 4.09 | 6.82 |
| GSM8K | Joint | 1319 | 937 | 935 | 997 | 1155 | 72 | 10 | 4.70 | 3.41 | 6.07 |
| Changed | Final | 400 | 259 | 258 | 272 | 338 | 22 | 8 | 3.50 | 1.00 | 6.25 |
| Changed | Joint | 400 | 256 | 254 | 266 | 332 | 19 | 7 | 3.00 | 0.50 | 5.50 |
| Chinese | Final | 250 | 155 | 156 | 169 | 203 | 14 | 1 | 5.20 | 2.40 | 8.40 |
| Chinese | Joint | 250 | 151 | 152 | 164 | 199 | 12 | 0 | 4.80 | 2.40 | 7.60 |
| No match | Final | 1319 | 946 | 946 | 1018 | 1172 | 83 | 11 | 5.46 | 4.09 | 6.82 |
| No match | Joint | 1319 | 937 | 935 | 997 | 1155 | 72 | 10 | 4.70 | 3.41 | 6.07 |

Ordinary is the separate greedy call. First is the greedy path in the expanded batch. Vote returns the first unaltered strip for the most common number. Any counts problems with at least one correct path, an upper bound for a chooser restricted to these nine. Final requires the correct number after a well-formed computation and a natural end. Joint additionally requires true equalities and agreement with the last result. Gains and losses compare Vote with First. The percentage-point difference and its paired 95% percentile interval use 10,000 draws of problem groups.

We used all 1,319 [GSM8K](https://arxiv.org/abs/2110.14168) main test problems. No match removes normalized exact questions from the writer’s training set. Changed repeats [GSM-Symbolic](https://arxiv.org/abs/2410.05229) variants in 100 groups of four. Chinese repeats the [MGSM](https://arxiv.org/abs/2210.03057) translation. The pictures of all 650 secondary problems match the earlier study byte for byte. These sets share some underlying problems. Public test questions have appeared in earlier studies. Exposure during pretraining is unknown.

The vote corrected 83 first replies and lost 11 on GSM8K. Its 1,018 answers left 154 more problems on which at least one attempt was correct. None of the primary questions was a normalized whole match to the fitted questions. In the earlier comparison, the same writer gave 258 correct answers on the changed quantities and 157 on Chinese problems. Here the first path gave 258 and 156.

## A correct final number can follow a wrong step

| Set | Rule | Stopped | Limit | Absent | Format error | Consistent | Consistent without joint credit | Final only |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GSM8K | First | 1314 | 5 | 0 | 10 | 1225 | 290 | 11 |
| GSM8K | Vote | 1319 | 0 | 0 | 6 | 1244 | 247 | 21 |
| Changed | First | 399 | 1 | 0 | 5 | 362 | 108 | 4 |
| Changed | Vote | 400 | 0 | 0 | 6 | 371 | 105 | 6 |
| Chinese | First | 246 | 4 | 0 | 4 | 227 | 75 | 4 |
| Chinese | Vote | 250 | 0 | 0 | 0 | 236 | 72 | 5 |

Stopped counts nonempty completed responses. A format error can coincide with a length limit. Consistent checks agreement of the last result and truth of the equalities. It does not check the interpretation of the problem. Final only counts correct answers without joint credit.

Of 1,244 internally consistent replies selected on GSM8K, 247 gave the wrong number. Another 21 replies gave the right number with flawed work. No selected solution reached its length limit. Agreement can favour the same mistaken interpretation several times.

## When the returned strip can no longer change

We followed [self-consistency](https://arxiv.org/abs/2203.11171). A completed answer with one vertical bar and a valid signed decimal to its right casts one vote. Two spellings of the same number count together as exact fractions. The earliest occurrence wins a tie, and path one is retained if there are no votes. The selected equations are never edited or executed during selection.

The [prefix result](certificate.md) gives a deterministic condition alongside statistical [adaptive sampling](https://aclanthology.org/2023.emnlp-main.761/). A leader must withstand every remaining vote going to a single rival. An earlier rival can still win a tie, a later one cannot. An unseen rival starts at zero. These counts give the first path at which every possible continuation would return exactly the same full reply.

| Set | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GSM8K | 0 | 0 | 0 | 0 | 576 | 304 | 132 | 118 | 189 |
| Changed | 0 | 0 | 0 | 0 | 152 | 100 | 46 | 37 | 65 |
| Chinese | 0 | 0 | 0 | 0 | 101 | 50 | 44 | 23 | 32 |

| Set | Computed | Decisive | Remainder | Remainder % | Kept first | No vote |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GSM8K | 11871 | 8273 | 3598 | 30.31 | 1149 | 0 |
| Changed | 3600 | 2563 | 1037 | 28.81 | 340 | 0 |
| Chinese | 2250 | 1585 | 665 | 29.56 | 223 | 0 |

All 17,721 paths ran. The remaining 5,300 are paths that a sequential implementation could have skipped. Prompt sharing, parallel execution and unequal path lengths prevent converting this percentage into a speed claim.

On 576 GSM8K problems the returned answer was already certain after five attempts, the earliest possible point. On 189 it still depended on the ninth. Across the three sets the rule for retaining the earliest solution chose the initial path 1,712 times. Selection used no reference answer.

## Vote compared with a separate greedy call

| Set | Score | Gained | Lost | Points | Low | High |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| GSM8K | Final | 84 | 12 | 5.46 | 4.02 | 6.90 |
| GSM8K | Joint | 73 | 13 | 4.55 | 3.18 | 5.91 |
| Changed | Final | 20 | 7 | 3.25 | 0.75 | 5.75 |
| Changed | Joint | 17 | 7 | 2.50 | 0.25 | 4.75 |
| Chinese | Final | 15 | 1 | 5.60 | 2.80 | 8.80 |
| Chinese | Joint | 13 | 0 | 5.20 | 2.80 | 8.00 |
| No match | Final | 84 | 12 | 5.46 | 4.02 | 6.90 |
| No match | Joint | 73 | 13 | 4.55 | 3.18 | 5.91 |

Both registered decisions passed, including joint correctness. The ordinary call took 399.95 s across 1,969 problems and the nine-path call 1,786.40 s. The latter took 4.47 times as long with a shared prompt. Restoring the model took a further 31.54 s. Changing the batch caused a change in the greedy actions on 159 problems. The two greedy calls gave identical actions on 1,810 requests. Their returned strips and stop decisions also matched on 1,810 requests. These are aggregate comparisons of two numerical execution paths. The vote is an optional slower setting subject to a [separate application trial](../field-studio/protocol.md).

## Measurement

The independent recount checked 1,969 request records including failures, all returned strips and 16 intervals. The largest absolute numerical difference was 0.00e+0. One CPU core, no swap and one RTX 4090 D for the GPU stages. Host memory is the process group peak. GPU memory is peak allocation. Energy covers the whole board, including other activity on that device.

| Stage | Wall s | CPU s | Host GiB | GPU GiB | Board Wh |
| --- | ---: | ---: | ---: | ---: | ---: |
| [panel](panel.json) | 141.44 | 141.26 | 0.64 | — | — |
| [observe](observe.json) | 792.59 | 113.11 | 1.58 | — | — |
| [emit](emit.json) | 2252.30 | 2239.15 | 4.00 | 14.49 | 165.41 |
| [reopen](reopen.json) | 343.30 | 343.03 | 1.65 | — | — |
| [grade](grade.json) | 8.23 | 7.94 | 0.87 | — | — |
| [check](check.json) | 9.90 | 9.67 | 0.71 | — | — |

[Sampler and decision](../../../equisymbol/calculation_paths/) · [Comparison](../../../research/calculation_paths/) · [Lean](../../../research/formal/CalculationPaths.lean)
