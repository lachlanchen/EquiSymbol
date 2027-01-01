# Does the reader use the name it just wrote?

Further training on paired Wikipedia questions improved two-step reading. The starting model found both answers on 83 of 256 pictured requests. Ordinary practice raised this to 108 and practice with exchanged questions to 105. Both new readers switched correctly on 18 of 128 pairs. Neither got both steps right on a majority of requests.

[Design before selection](protocol.md) · [Original 2Wiki study](https://aclanthology.org/2020.coling-main.580/) · [Roster](population.json) · [New course](course.json) · [First reader](../carried-answer/) · [Model code](../../../equisymbol/carried_question.py)

## Hold the second page fixed

The first page gives a subject. The same second page contains two passages giving the same kind of fact about two subjects. In each request, the model reads a question and the first page, emits a strip, and puts the strip before its reading of the question. A fresh call sees the second page and this combined question. The connection is an actual sequence of glyphs. The reader receives neither article titles nor a list of choices. The caller supplies the passages in order.

We reserved 128 pairs of development questions from 512 distinct Wikipedia titles after excluding the earlier panels, training articles and the prespecified overlaps. We checked for shared question wording, long shared passages, and overlaps with the other study collections. The questions come from structured templates. These checks cannot rule out every recurring topic or fact. There are 896 distinct printed files. Type uses the same 256 questions. Both MuSiQue checks repeat earlier material.

The [starting reader](../carried-answer/carry.json) supplies all 26,678,215 adjustable weights. From a further 12,288 training pairs we removed 10 because exchanging questions exposed an answer in the question. The remaining 12,278 pairs have the same final relation within a pair. Each member supplies three tasks, each shown twice. Find the first reply, find the final answer on the joined pages and find it on the second page after a supplied strip. Both schedules also repeat 3,050 earlier batches with an action divergence penalty against the starting state.

* **Ordinary** sees the original first answer and question twice on the second page.
* **Crossed** sees that pairing once. On the second presentation the first answer stays in place and the question changes to its partner's. The correct answer still refers to the inserted subject. These combinations are an intervention we constructed.

## Actual replies

| Source | Training | Questions | First | Final | Both | Joined | B alone | Exchange | Other fact | Both pairs of answers | Both switch |
| --- | --- | ---:| ---:| ---:| ---:| ---:| ---:| ---:| ---:| ---:| ---:|
| 2Wiki pictures | Carry | 256 | 160 | 122 | 83 | 109 | 102 | 38 | 91 | 14 | 9 |
| 2Wiki pictures | Ordinary | 256 | 181 | 145 | 108 | 125 | 115 | 26 | 117 | 24 | 18 |
| 2Wiki pictures | Crossed | 256 | 179 | 143 | 105 | 126 | 114 | 14 | 129 | 22 | 18 |
| 2Wiki type | Carry | 256 | 168 | 129 | 92 | 114 | 107 | 39 | 99 | 15 | 12 |
| 2Wiki type | Ordinary | 256 | 188 | 152 | 118 | 133 | 123 | 27 | 119 | 25 | 18 |
| 2Wiki type | Crossed | 256 | 189 | 153 | 117 | 133 | 121 | 12 | 130 | 27 | 21 |
| MuSiQue A | Carry | 128 | 97 | 86 | 67 | 73 | 69 | 51 | 15 | 20 | 2 |
| MuSiQue A | Ordinary | 128 | 94 | 82 | 65 | 76 | 72 | 45 | 14 | 18 | 2 |
| MuSiQue A | Crossed | 128 | 95 | 83 | 65 | 77 | 71 | 44 | 17 | 17 | 1 |
| MuSiQue B | Carry | 92 | 62 | 60 | 45 | 46 | 44 | 39 | 13 | 12 | 1 |
| MuSiQue B | Ordinary | 92 | 66 | 59 | 46 | 46 | 48 | 38 | 11 | 13 | 1 |
| MuSiQue B | Crossed | 92 | 69 | 59 | 47 | 47 | 49 | 32 | 12 | 14 | 2 |

Answers are normalized exact matches. Both requires a correct first and final answer on one request. Joined asks once on the two passages together. B alone omits the first page and reply. Exchange inserts the reply actually produced on the partner request. Other fact counts the partner's answer after this change, excluding an answer also credited to the recipient. The last two columns use half as many pairs as questions. The first requires both answers on each request. Both switch additionally requires both final answers to follow the exchanged subjects. We count failures and refusals in the denominators.

Ordinary gained 30 fully correct requests and lost five against Carry, a net gain of 9.77 percentage points (95% interval 5.47 to 14.06). Of its 145 correct final answers, 37 came after an incorrect first step. Exchanging questions during training gained three strict switches and lost three relative to ordinary practice. The difference in fully correct replies was −1.17 points, with an interval from −3.52 to 1.56.

| Difference on 2Wiki pictures | Units | Gains | Losses | Points | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Crossed minus Ordinary, both switches per pair | 128 | 3 | 3 | 0.00 | -3.91 to 3.91 |
| Crossed minus Ordinary, both answers | 256 | 4 | 7 | -1.17 | -3.52 to 1.56 |
| Crossed minus Ordinary, first reply | 256 | 2 | 4 | -0.78 | -2.73 to 1.17 |
| Crossed minus Ordinary, final reply | 256 | 4 | 6 | -0.78 | -3.13 to 1.56 |
| Ordinary minus Carry, both answers | 256 | 30 | 5 | 9.77 | 5.47 to 14.06 |
| Crossed minus Carry, both answers | 256 | 28 | 6 | 8.59 | 4.30 to 12.89 |
| Ordinary final minus joined | 256 | 33 | 13 | 7.81 | 3.13 to 12.50 |
| Ordinary final minus B alone | 256 | 42 | 12 | 11.72 | 6.64 to 17.19 |
| Ordinary final minus exchange | 256 | 123 | 4 | 46.48 | 40.23 to 52.34 |
| Crossed final minus joined | 256 | 32 | 15 | 6.64 | 1.56 to 12.11 |
| Crossed final minus B alone | 256 | 42 | 13 | 11.33 | 5.86 to 16.80 |
| Crossed final minus exchange | 256 | 131 | 2 | 50.39 | 44.14 to 56.64 |

The fixed analysis takes 10,000 percentile draws of complete pairs with PCG64 seed 30270425. It describes variation across selected article groups for these two fits. It cannot measure uncertainty across training runs. A switch tests dependence on an intermediate subject under an inconsistent question. A reader can make a correct final guess despite a wrong first reply.

## Which part of the lesson changed?

On the [first 64 training pairs](mechanism.md) only, we measured both assignment penalties at fixed weights. Mean penalties use natural logarithms. Center evaluates one penalty at the mean margin. Extra is the nonnegative difference between the average penalty and Center. [Eleven Lean declarations](kernel.json) include a lower bound of one bit on the average of the two penalties for a model blind to the inserted subject. Neither this bound nor a preference for the correct pairing ensures correct free answers. A [counterexample](../../../docs/reading-mathematics.md) prefers one fact on all four inputs.

| Reader | Intact | Switched | Center | Extra | Below one bit | Both margins positive | Follows subject twice | All four signs right |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Carry | 0.0003762 | 0.0004773 | 0.0001428 | 0.0002840 | 64 | 64 | 64 | 56 |
| Ordinary | 0.000003605 | 8.554e-7 | 0.000001528 | 7.025e-7 | 64 | 64 | 64 | 62 |
| Crossed | 0.000001554 | 2.061e-7 | 5.426e-7 | 3.375e-7 | 64 | 64 | 64 | 63 |

The last four columns count pairs out of 64. Following the subject means that changing its name moves the log odds in the right direction with either question held fixed. Four signs further requires the desired fact to beat its competitor in every comparison.

On the training sample all three readers already preferred the right joint assignment on both versions of every pair. Ordinary got all four individual comparisons right on 62 pairs and Crossed on 63. That small difference on familiar material did not predict an advantage in strict switching on held-out pictures.

## How much work?

| Fit | Updates | Requests | Views | Loop s | Job s | Peak GPU GiB | Peak host GiB | Board kJ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 12,432 | 206,858 | 381,805 | 400.52 | 427.25 | 10.21 | 4.06 | 118.97 |
| Crossed | 12,432 | 206,858 | 381,793 | 402.53 | 429.31 | 10.64 | 5.52 | 119.46 |

The memory figures are allocated GPU memory and the host control group peak. The whole-board counter includes other users of that board during the measured interval. Both fits used one RTX 4090 D in sequence. There was no process swap. The larger view requirement determined the shared batch plan. The number of overlapping views may differ with question length. A [discarded check](preflight.json) exercised 15 optimizer steps. Collecting the three readers' outputs with one CPU core took 4132.5 seconds. First readings can be reused across controls. The [independent recount](check.json) checked 10,980 response records and 108 contrasts against the [joint archive](freeze.json). The [results](result.json), [training probe](assignment.json), [ordinary fit](ordinary.json) and [crossed fit](crossed.json) keep original record hashes and aggregate measurements.

## Decision

| Reader | Majority both | Beats exchange | Beats B | Beats Carry | Within 3 points of joined | Retains A | Retains B |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ordinary | No | Yes | Yes | Yes | Yes | Yes | Yes |
| Crossed | No | Yes | Yes | Yes | Yes | Yes | Yes |

Majority and progress over Carry use both steps. The other 2Wiki comparisons in this table use final answers. Beating a comparator requires a positive lower limit. Retention uses the earlier MuSiQue panels and a five-point tolerance. Crossed practice also needs a positive lower limit on the strict switch comparison with Ordinary and a lower limit of at least minus three points on both-answer accuracy.

Keep Carry in the experimental [two-page application](../two-readings/). Both candidate fits missed the majority requirement. The crossed lesson also missed both criteria for attributing a gain to the exchange itself. The additional practice helped on the Wikipedia material, with no consistent gain on the earlier MuSiQue questions. A useful next test would isolate where a reader loses the answer after a verified first step.

## Can agreement protect the reader?

We tested a [fixed display rule](agreement.md) after seeing the training results. Take the same model and read the joined pages once. Show the two-step answer only if the first reply exists and the final glyph packet is nonempty and identical to the one from the joined pages. The table counts requests with both answers correct among the chains shown. These are the same questions as above.

| Ordinary | All questions | Before filtering | After filtering | Good chains hidden | Wrong first, correct final still shown |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2Wiki pictures | 256 | 108/256 | 85/167 | 23 | 26 |
| 2Wiki type | 256 | 118/256 | 98/177 | 20 | 25 |
| MuSiQue A pictures | 128 | 65/124 | 50/83 | 15 | 15 |
| MuSiQue B pictures | 92 | 46/91 | 32/55 | 14 | 10 |

On 2Wiki pictures, requiring agreement increased precision from 42.2% to 50.9%. Both paths could give the same final answer even when the intervening name was wrong. Among 167 agreements, 26 had only the final answer right, 42 had only the first right and 14 had neither right. No pictured panel reached the required 80% precision. The application keeps both replies visible for inspection.

Even an oracle choosing among the three intact pictured chains could solve at most 115 of the 256 requests. For each request its best score is the maximum of three binary correctness indicators. Summing these maxima counts the union of successes. Adding all three typed chains raises the union to exactly 128. No selector among those six saved chains can reach a strict majority. A reader that draws a new conclusion from their evidence is outside this bound. The next learning problem is especially clear on the 73 pictured Ordinary requests where the first answer was already correct and the second was wrong.

[Aggregate counts](agreement.json) · [Calculation](../../../research/crossed_lessons/agreement.py) · [Checks](../../../tests/test_chain_agreement.py)

## What followed the correct first name?

We [compared the reply strings](../../../research/crossed_lessons/misses.py) on the [same 256 questions](misses.json) after checking the aggregate results. We used the original normalization and kept every original grade. Among the 73 pictured misses at step two after a correct first answer from Ordinary, 13 replies were strict substrings of the desired answer and 17 contained it plus other marks. One gave no normalized answer. The other 42 fell outside these categories. None exactly matched the competing answer or repeated the first name.

Substring overlap does not prove the reader selected the right place. A short numeral could also be part of a different date. Nevertheless, merely teaching the reader to reject the other subject's answer would miss many errors. On 67 of the 73 misses, typing the same material still gave the correct first answer and a wrong second answer. Typing recovered both answers in four cases. In two cases the first answer itself failed. These observations suggest testing how the reader decides where to begin and end a quotation while preserving its ability to select the fact.
