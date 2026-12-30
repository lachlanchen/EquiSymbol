# How much does remembering where to look help a reader?

The reader scored **75.89 F1 and 68.23 exact match** on all 7,983 English questions from the 500 development conversations in [CoQA](https://stanfordnlp.github.io/coqa/). It read a single printed page per conversation. For the 7,483 follow-ups, appending the previous user question raised F1 by **4.57 points**. Passing forward a distribution over the marks on the page added **1.00 point**.

[Plan](protocol.md) · [learning rule](learning.md) · [all scores and paired differences](result.json) · [independent check](check.json) · [reader](../../../equisymbol/turn_reader.py) · [release record](release.json)

## What moves between questions

The camera recovers a stream of shapes and their source locations. The reader can mark a start and end in that stream or choose one of eight short replies learned from frequent training responses. The latter cover responses that an extractive reader cannot always point to. Both actions return pixels. The earlier answer, reference answers and marked passages used in training are absent at inference.

* **Current** sees the present question.
* **Words** also sees the previous question if it fits. This can resolve a pronoun or name an event omitted from the follow-up.
* **Motion** sees the same question stream. It also predicts how far the next focus will move from the previous distribution over page marks. The previous prediction depends on the two questions then visible, so a turn can draw on at most two earlier questions. The system recomputes the location distribution from each input. It never expands a transcript of model replies.

A displacement band may cover fewer possible marks at a page edge. Dividing its predicted contribution by its expectation under uniform attention removes this edge effect. Uniform attention then recovers the scores of the same reader with the location term disabled. Prefix sums over the preceding distribution let the reader evaluate whole bands without a dense matrix of pairs of marks. The [derivation and Lean proofs](derivation.md) give the precise conditions and limits.

## Which part mattered?

| Reader or intervention | All F1 | All EM | First F1 | Later F1 |
|---|---:|---:|---:|---:|
| [Earlier Joint](../reading-windows/) | 34.12 | 18.63 | 55.65 | 32.68 |
| Current | 70.61 | 63.68 | 84.39 | 69.69 |
| Words | 74.95 | 67.33 | 85.35 | 74.25 |
| **Motion** | **75.89** | **68.23** | **85.36** | **75.25** |
| Motion, uniform attention | 74.38 | 66.89 | 85.36 | 73.64 |
| Motion, reversed attention | 72.76 | 65.54 | 85.36 | 71.91 |
| Motion, all history removed | 68.31 | 61.52 | 85.36 | 67.17 |
| Motion, another page in the same domain | 15.36 | 14.47 | 5.34 | 16.03 |
| Motion, typed page | 76.72 | 69.20 | 85.51 | 76.13 |

All scores are percentages of the original turns, including failures. EM is the official reference-averaged exact match score. The printed Motion run gave **6,012 quotations and 1,895 choices of a learned reply**. Seventy-six questions had no return and four returns contained unavailable marks. Assigning all 80 zero strict credit gave the same aggregate as the original evaluator. The earlier Joint lacked the extra task training and action inventory. Its difference from Motion includes those changes. Current, Words and Motion isolate the history effects.

| Contrast on later questions | F1 change in points (95% interval) | Higher / lower |
|---|---:|---:|
| Words vs Current | +4.57 [3.80, 5.32] | 949 / 545 |
| Motion vs Words | +1.00 [0.55, 1.47] | 347 / 257 |
| Motion vs uniform | +1.61 [1.20, 2.02] | 281 / 135 |
| Motion vs reversed | +3.34 [2.83, 3.85] | 467 / 165 |
| Motion vs cleared | +8.08 [7.30, 8.86] | 1,182 / 479 |
| Motion vs another page | +59.23 [57.52, 60.93] | 5,128 / 231 |
| Motion vs typed page | −0.88 [−1.51, −0.36] | 112 / 204 |

The first two rows compare separate fits. The next three change the available history in the same Motion fit. Full conversations were resampled together within domain in 10,000 paired bootstrap draws. Later F1 ranged from 71.65 on school passages to 80.56 on Wikipedia (literature 72.03, children's stories 75.46, news 76.65). All-turn F1 was 76.55 for the 100 previously studied stories and 75.73 for the other 400. These are repeatedly studied public development data, with unknown exposure in earlier training. The conclusion concerns this reading task on clean print.

## How many choices can change?

[Holding question features fixed](stability.md), an action beats a rival under every possible earlier distribution if it beats that rival at every single earlier mark. This follows from linearity of the unnormalized scores. The [saved-score analysis](sensitivity.json) checked 7,412 later turns, excluding 71 unavailable. For **3,732**, the leading action stayed ahead at every mark. For 3,680 a rival could win at some mark, although that concentration of attention might never occur. There were no unresolved numerical ties. The lower quartile and median certified total-variation radii were 0.175 and 1.000, capped at one. In the actual comparison with uniform attention, 553 decisions changed and 524 changed the visible reply. A stable answer can still be wrong.

## Data, costs and limits

The [census](census.json) removed 63 matching stories, 22 sharing a normalized run of 80 or more characters and ten empty or overlength sources. The [training projection](course.json) retained 107,434 turns from 7,104 stories. Question strings can recur across stories (1,886 development occurrences). Of 247,282,252 training mark positions for Words and Motion, 977 lacked a mapped shape. There were 11,226 weak span labels and 4,527 questions without a reply target. Each fit made three passes, using the final weights without development selection.

Each reader had 32,066,037 parameters, 22,639,869 trainable. The [Current](current.json), [Words](words.json) and [Motion](motion.json) fits took 781, 801 and 806 seconds on a single RTX 4090 D. Whole-board readings across these jobs were 233.0, 239.1 and 240.5 kJ. The [Motion measurement](read-motion.json) recorded 4.25 seconds to load, 3.28 seconds for the first page capture and 0.60 seconds for its first question. A warm pass including 500 captures and serialized answers took 78.65 seconds. Question time excluding page capture had median 8.87 ms and 95th percentile 13.69 ms. This clock excludes printing, application startup, HTTP and display.

A [numerical replay](numerical-replay.md) preserves the earlier last-bit discrepancies and checks the resulting decisions. The independent recount covered 105,379 records over all conditions and 90 intervals. The selected Motion model is an optional page reader. It cannot compose an unconstrained answer, guarantee a correct location or establish whether a document is true. A new page should start a new history. The research release keeps passages, question-level predictions, glyphs and fitted assets local.
