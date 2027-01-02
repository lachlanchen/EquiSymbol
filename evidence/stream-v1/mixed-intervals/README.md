# Which marks on the page answer the question?

[Plan](protocol.md) · [Architecture](method.md) · [Training](fit.json) · [Frozen replies](emit.json) · [Scoring](grade.json) · [Independent check](check.json)

**Read found 540 of 676 drawings and 213 of 676 word answers.** Both questions were correct in both printings for 37 of 338 cases, compared with 39 for Change and 10 for Writer. Across 307 linked groups, the difference from Change was −0.59 percentage points (paired 95% interval −4.13 to +2.99). We retained the earlier reader.

## Two questions on the same page

The [earlier study](../mixed-quotes/) inserted an actual drawing at the location of one answer in each [MLQA paragraph](https://arxiv.org/abs/1910.07475). The second printing moved that drawing to the other answer. We used the same 338 cases, 676 pictures and 1,352 questions. The camera retained the full layers of each reading. The experiment changes the reader after that step. These are repeated articles with constructed picture placements.

Writer is the previous quotation writer. Change chooses between a quotation and a drawing. After selects a response using attention at the end of the question. Read selects one interval of 1 to 128 marks. Blind uses the same new architecture trained at the end of the page before the question is present. Available counts questions that a legal interval could answer. It is an upper bound on extraction from this reading.

| Language | Reader | Cases | Words | Drawings | Answers | Both | All four | Literal |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All | Writer | 338 | 269 | 132 | 401 | 56 | 10 | 363 |
| All | Change | 338 | 237 | 545 | 782 | 195 | 39 | 748 |
| All | After | 338 | 236 | 547 | 783 | 189 | 34 | 749 |
| All | Blind | 338 | 5 | 428 | 433 | 0 | 0 | 433 |
| All | Read | 338 | 213 | 540 | 753 | 184 | 37 | 724 |
| All | Available | 338 | 658 | 670 | 1328 | 652 | 318 | — |
| English | Writer | 128 | 133 | 79 | 212 | 43 | 10 | 191 |
| English | Change | 128 | 123 | 218 | 341 | 104 | 28 | 320 |
| English | After | 128 | 120 | 215 | 335 | 99 | 23 | 315 |
| English | Blind | 128 | 2 | 190 | 192 | 0 | 0 | 192 |
| English | Read | 128 | 114 | 227 | 341 | 104 | 25 | 324 |
| English | Available | 128 | 254 | 256 | 510 | 254 | 126 | — |
| Chinese | Writer | 82 | 61 | 24 | 85 | 7 | 0 | 79 |
| Chinese | Change | 82 | 54 | 132 | 186 | 45 | 7 | 181 |
| Chinese | After | 82 | 53 | 137 | 190 | 45 | 7 | 185 |
| Chinese | Blind | 82 | 0 | 80 | 80 | 0 | 0 | 80 |
| Chinese | Read | 82 | 29 | 124 | 153 | 24 | 3 | 150 |
| Chinese | Available | 82 | 151 | 162 | 313 | 149 | 69 | — |
| German | Writer | 64 | 45 | 14 | 59 | 3 | 0 | 52 |
| German | Change | 64 | 36 | 95 | 131 | 27 | 3 | 126 |
| German | After | 64 | 37 | 96 | 133 | 26 | 3 | 127 |
| German | Blind | 64 | 1 | 77 | 78 | 0 | 0 | 78 |
| German | Read | 64 | 38 | 94 | 132 | 31 | 6 | 125 |
| German | Available | 64 | 126 | 126 | 252 | 124 | 61 | — |
| Spanish | Writer | 64 | 30 | 15 | 45 | 3 | 0 | 41 |
| Spanish | Change | 64 | 24 | 100 | 124 | 19 | 1 | 121 |
| Spanish | After | 64 | 26 | 99 | 125 | 19 | 1 | 122 |
| Spanish | Blind | 64 | 2 | 81 | 83 | 0 | 0 | 83 |
| Spanish | Read | 64 | 32 | 95 | 127 | 25 | 3 | 125 |
| Spanish | Available | 64 | 127 | 126 | 253 | 125 | 62 | — |

For each case there are two word answers and two drawings. Both counts pages with the two answers right. All four requires both answers in both printings. Word evaluation uses the first reference after Unicode compatibility normalization and whitespace removal. Drawing evaluation requires the specific occurrence and its original pixels. Literal counts all exact drawing answers plus exact spellings of words.

Of the 463 word failures, 18 lacked a legal answer in the reading. In the other 445 the reading contained an acceptable interval. The learner could select 540 of the 670 available drawings. The 658 available word targets were harder to select. Read found 114 of 256 word answers on English pages, 29 of 164 on Chinese pages, 38 of 128 on German pages and 32 of 128 on Spanish pages. The training material comprised 1,736 English pairs and 1,736 Chinese pairs.

## Paired comparisons

| Read against | Score | Gains | Losses | Points | Low | High |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| After | All four | 20 | 17 | 0.89 | -2.62 | 4.42 |
| After | Words | 51 | 73 | -3.40 | -7.02 | 0.15 |
| After | Drawings | 43 | 47 | -1.04 | -4.19 | 2.19 |
| Blind | All four | 37 | 0 | 10.95 | 7.76 | 14.33 |
| Blind | Words | 166 | 0 | 30.77 | 27.15 | 34.57 |
| Blind | Drawings | 126 | 44 | 16.57 | 12.06 | 21.15 |
| Change | All four | 18 | 20 | -0.59 | -4.13 | 2.99 |
| Change | Words | 53 | 75 | -3.55 | -7.23 | 0.00 |
| Change | Drawings | 43 | 46 | -0.74 | -3.79 | 2.28 |
| Writer | All four | 30 | 3 | 7.99 | 4.85 | 11.28 |
| Writer | Words | 42 | 93 | -8.28 | -11.93 | -4.68 |
| Writer | Drawings | 275 | 1 | 60.36 | 56.42 | 64.24 |

Each contrast resamples linked articles 10,000 times with PCG64 seed 30270604. Low and High give the paired percentile 95% interval in percentage points. Gains and losses count cases, including a one-answer change on either of the two requests of a given type. The unit of comparison for All four is the entire set of four replies.

The difference from Blind was +10.95 percentage points on the four-answer outcome (+7.76 to +14.33). The control makes the same choice on both questions, so two distinct replies on one page are out of reach for it. The individual differences were +30.77 points on words and +16.57 points on drawings. Dependence on the question and improvement over Change are separate claims.

## Learning an interval

The fitted layer adds 98,867 parameters to a projected 4B model. One forward pass supplies query and key products for all heads and a score for starting the reply on each mark. Three local convolutional layers place weights on starts, ends and the interior. A running sum gives the interior term for all lengths at a fixed start. A bias for length can make one right edge preferable at one starting position and another right edge preferable elsewhere. [Derivation](theory.md), [Lean source](../../../research/formal/MixedIntervals.lean) and [kernel output](kernel.json) cover the scores and the projection of an interval onto each image layer.

We retained 3,472 annotated training pairs and used the last update after ten passes. The two layers shared the initial parameters and batch order. Each received 69,440 examples over 2,900 updates. Training took 17.8 s for Read and 16.2 s for Blind, separate from the forward passes needed to collect the observations. A separate CPU pass verified 2,704 packets including 2,015 with unnamed shapes. The original and proposed images differed on 820 replies.

We checked 169,719,624 interval scores including the selected locations. Recalculation in double precision changed 0 maxima. The [independent check](check.json) covered 6,760 decision records and 12 intervals. One CPU core, no swap and one RTX 4090 D for the GPU stages. Host memory is the process group peak. GPU memory is peak allocation. Energy covers the whole board, including other activity on that device.

| Stage | Wall s | CPU s | Host GiB | GPU GiB | Board Wh |
| --- | ---: | ---: | ---: | ---: | ---: |
| [course](course.json) | 1370.92 | 1370.01 | 1.81 | — | — |
| [observe](observe.json) | 352.09 | 335.55 | 5.92 | 9.59 | 24.25 |
| [fit](fit.json) | 36.36 | 36.00 | 1.99 | 2.95 | 1.50 |
| [emit](emit.json) | 534.36 | 518.16 | 5.89 | 9.59 | 16.19 |
| [reopen](reopen.json) | 549.16 | 548.54 | 1.64 | — | — |
| [grade](grade.json) | 29.61 | 29.46 | 1.18 | — | — |
| [check](check.json) | 0.60 | 0.60 | 0.60 | — | — |

## Using the reader

The layer missed two criteria, improvement over the earlier readers and at least 338 correct word answers. Keep it as a [research option](application_result.md). In particular, avoid treating a completed selection as an indication that the page contains the requested fact.

The method always chooses a location on a valid page. A probability describes a competition among intervals, including when none answers the question. On a page without the answer, look for evidence elsewhere. The [workstation check](application.md) uses a separate decision for installation.

## Recovery and scope

The [emission record](emit.json) includes the first failed launch at the first blind interval. The inference path passed compact 16-bit indices to an operation that required wider indices. Zero packets had been written. Conversion to the same 64-bit indices as in training preceded the complete run with unchanged trained weights. The stage times cover completed runs. Read used 1,352 forwards at the question boundary. Blind used 676 at the page boundary and repeated each choice on the second question.
