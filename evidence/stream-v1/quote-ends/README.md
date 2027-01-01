# Where an answer ends

Ends got both steps right on **111 of 256** new pictured questions. Ordinary got 110. Two became correct and one became wrong, a difference of +0.39 percentage points (95% interval −0.78 to +1.95). The new loss did not clear the transfer criterion.

[Design before selection](protocol.md) · [New cohort](population.json) · [Earlier comparison](../crossed-lessons/) · [Training](ends.json) · [Readings](read.json) · [Seal](freeze.json) · [Grades](result.json) · [Recount](check.json)

## A decision on pictured pages

The first page supplies a subject. The reader carries its first reply into a question on a second page, which gives two facts about different subjects. Each reply is a sequence of marks cut from the visible pages. Both models face the same pictures, questions, candidate windows and choice to decline. No reference strip goes into either reading.

We retained 128 new pairs from the [2WikiMultiHopQA](https://aclanthology.org/2020.coling-main.580/) development set. They cover 512 distinct article titles after screening the training titles, questions and passage fragments and excluding earlier cohorts. These are new questions from a familiar task. The other three sets were seen in previous evaluations.

| Set | Reader | Questions | First | Final | Both | Joined | B alone | Swap | Follow swap | Switch |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2Wiki new | Ordinary | 256 | 189 | 140 | 110 | 127 | 111 | 24 | 124 | 23 |
| 2Wiki new | Ends | 256 | 188 | 142 | 111 | 127 | 111 | 23 | 121 | 23 |
| 2Wiki earlier | Ordinary | 256 | 181 | 145 | 108 | 125 | 115 | 26 | 117 | 18 |
| 2Wiki earlier | Ends | 256 | 180 | 144 | 105 | 124 | 112 | 31 | 118 | 19 |
| MuSiQue A | Ordinary | 128 | 94 | 82 | 65 | 76 | 72 | 45 | 14 | 2 |
| MuSiQue A | Ends | 128 | 94 | 83 | 66 | 76 | 71 | 46 | 15 | 2 |
| MuSiQue B | Ordinary | 92 | 66 | 59 | 46 | 46 | 48 | 38 | 11 | 1 |
| MuSiQue B | Ends | 92 | 67 | 58 | 45 | 46 | 48 | 37 | 11 | 1 |

First and Final require a correct strip at the respective step. Both requires the two for one question. Joined uses one call on both pages. B alone uses the second page with no first reply. Swap keeps the original target but inserts the other question’s first reply. Follow swap counts answers that switch to the other fact. Switch counts pairs that get both answers right on both questions and follow both substitutions. Its denominator is half the question count.

## Transfer and retention

| Both steps right, Ends minus Ordinary | Gains | Losses | Points | 95% interval |
| --- | ---: | ---: | ---: | ---: |
| 2Wiki new | 2 | 1 | 0.39 | −0.78 to 1.95 |
| 2Wiki earlier | 0 | 3 | −1.17 | −2.73 to 0.00 |
| MuSiQue A | 1 | 0 | 0.78 | 0.00 to 2.34 |
| MuSiQue B | 1 | 2 | −1.09 | −5.43 to 2.17 |

All intervals use 10,000 paired percentile draws of whole pairs with PCG64, seed 30270426. The reader with the new loss found 142 final answers on 256 new requests. The difference against B alone was +12.11 points (+7.03 to +17.19), against exchanging intermediate replies +46.48 points (+40.23 to +53.13) and against joining both pages +5.86 points (+1.56 to +10.16). These contrasts test the contribution of the intermediate marks. They do not isolate the loss.

## When the first answer was right in both readings

We restricted this diagnosis to questions both models started correctly. Substring counts a strict inclusion in either direction after normalization. A short string can coincide with part of a wrong answer by chance. All other tables count every request.

| Set | Reader | Shared | Correct | Substring | Other | Empty |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2Wiki new | Ordinary | 187 | 109 | 29 | 49 | 0 |
| 2Wiki new | Ends | 187 | 110 | 29 | 48 | 0 |
| 2Wiki earlier | Ordinary | 179 | 106 | 30 | 42 | 1 |
| 2Wiki earlier | Ends | 179 | 105 | 30 | 43 | 1 |
| MuSiQue A | Ordinary | 94 | 65 | 7 | 21 | 1 |
| MuSiQue A | Ends | 94 | 66 | 7 | 20 | 1 |
| MuSiQue B | Ordinary | 66 | 46 | 6 | 13 | 1 |
| MuSiQue B | Ends | 66 | 45 | 6 | 14 | 1 |

Both models got the first answer right in 187 of 256 new questions. The same 29 cases produced a strict substring mismatch in both models. The only change of category within these 187 questions was one other error becoming correct. The bound below concerns mass at a shared boundary. It cannot guarantee the best strip on a whole page.

## One change to training

We repeated the [Ordinary course](../crossed-lessons/course.json) from the same Carry weights. The two runs have the same 26,678,215 parameters, all 12,432 update batches in the same order, and the same reader at inference. Ends adds a conditional loss on the paired Wikipedia examples. If Z is the correct probability mass, S the mass sharing any target start and E the mass sharing any target end, the new term is ½ log(SE/Z²) in natural units. Each start belongs to a single window, including when the same text occurs more than once. [Implementation](../../../research/quote_ends/loss.py) · [Gradient tests](../../../tests/test_quote_ends.py) · [Device check](preflight.json).

Let a, b and c be the wrong masses sharing only the start, only the end, or both. Multiplying (Z+a+c) by (Z+b+c) gives at least Z² + Z(a+b+c). A loss below ½ log 2 therefore puts the correct set ahead of all such alternatives combined. Another span sharing neither endpoint could still win. [Lean proof](../../../research/formal/QuoteEnds.lean) · [Kernel check](kernel.json).

The final fit used one RTX 4090 D for 431.1 seconds with 10.21 GiB of peak allocated device memory. The whole board registered 125.00 kJ over the recorded interval. Generating the two sets of readings took 3306.5 seconds on one CPU core. All 7,320 reading routes were fixed before grading. The 476 repeated Ordinary records matched the earlier archive. An independent recount verified 48 intervals. Only aggregate results and digests are published.

## Decision

Retain [Carry in the experimental app](../two-readings/). The endpoint loss preserved earlier MuSiQue scores within the specified margin but improved neither the substring error count nor the complete-chain rate reliably. Both steps were correct on fewer than half of the new requests. Further work should test what helps the reader select the intended fact among alternatives on the second page.
