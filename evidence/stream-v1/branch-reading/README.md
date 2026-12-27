# When one reading is insufficient

A small Chinese reader can solve questions whose answer has to be inferred from the passage. It can also save work by reading the passage once for every alternative on the sheet. On C³ the saved work came at a cost of **139 fewer questions correct in both fonts**. The more accurate reader spent an extra 0.62 ms per warm call in this comparison.

[Design](protocol.md) · [Mathematics](theory.md) · [Code](../../../equisymbol/branches/) · [Run on your own sheets](../../../docs/reading-options.md) · [Test a notice](notices.md)

## One picture in, original ink out

The sheet has a passage, a question and the answer choices. The [eye](../ink-span/) locates the marks and produces distributions over shapes. A new occurrence of an existing boundary marker scores each choice. Selecting a choice also selects its source rectangles. The system returns a sequence of marks and an image assembled from those rectangles. The reader receives no field transcription, option numbers, text embeddings or answer bank. It inherits a Chinese PERT language model adapted to photographed intervals. It does not use Qwen at inference. Earlier exposure of the initializer to these items is unknown.

* **Full** makes a fresh bidirectional representation of the passage for each alternative. All alternatives run in one batch.
* **Shared** lets the answers look back at the passage and question. Its passage and question never see the alternatives. It computes their common state once.
* **Repeat** applies that same directed mask and those same weights to a physical copy per alternative. The [projection identity](../../../research/formal/BranchReading.lean) guarantees equality of scores in exact arithmetic at inference. It says nothing about equivalence to Full.

## Accuracy

An answer counts once only if both the square and the proportional print give the correct choice and complete original ink. The last three columns use Shared with the common content, question alone or passage alone hidden. They preserve the layout. The final two rows partition All by whether the complete visible answer occurs in the passage.

| Source | Questions | Full | Shared | Repeat | Choices alone | Without question | Without passage |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dialogue | 825 | 538 | 484 | 484 | 226 | 452 | 267 |
| Mixed | 994 | 667 | 582 | 582 | 325 | 491 | 355 |
| All | 1819 | 1205 | 1066 | 1066 | 551 | 943 | 622 |
| Wording in passage | 381 | 314 | 279 | 279 | 108 | 241 | 120 |
| Wording absent | 1438 | 891 | 787 | 787 | 443 | 702 | 502 |

The 10,000 paired draws resample 1,353 document groups. Shared trailed Full by 7.64 percentage points (95% interval 5.21 to 10.09). It gained 6.76 points (4.77 to 8.77) over hiding the question and 28.31 (25.33 to 31.26) over showing the choices alone. On the 1,438 questions without a matching passage span, seeing the passage added 19.82 points (16.55 to 23.11). A repeated uniform choice would get 524.83 correct in expectation. Always selecting the first choice got 466. The controls test the trained reader. They do not establish that a successful answer requires abstract reasoning.

Two of 3,638 prints overflowed. Shared and Repeat agreed on all 3,636 completed views. Reversing the panels changed three selections after restoring the original order. The registered denominator retains both overflows, so 3,633/3,638 fell short of 99.9%. No exact ties occurred. Every completed reply in all seven conditions preserved the ink of its chosen option. The test of Shared also failed the five-point tolerance against Full. Neither arm is certified for production. The [local research mode](../../../docs/reading-options.md) lets readers examine both.

## Matched training and timing

We started both [fits](shared.json) from the same [weights](../whole-intervals/whole.json) and updated 78,364,418 of 85,836,590 coefficients, with identical groups of eight examples, order and seed. Three passes over 19,714 images made 7,395 optimizer updates in each arm. Each [saved](full.json) state reproduced the final check after reloading. Time in the update loop was 190.15 s for Shared and 308.84 s for Full. Board counters over the training measurements gave 48.06 and 92.66 kJ. Peak allocations were 3.24 and 5.19 GiB.

Each inference measurement covers 128 complete calls on a single RTX 4090 D from an opened picture through a returned EQG and PNG. The table shows medians over three rotated passes. The joules are whole-board readings. None includes drawing an input from text or loading the model.

| Method | Time for 128 | Time per image | Joules for 128 |
|---|---:|---:|---:|
| Full | 1.221 s | 9.54 ms | 201.67 |
| Repeat | 1.249 s | 9.76 ms | 200.32 |
| Shared | 1.141 s | 8.91 ms | 173.00 |

Repeat took 1.095 times as long as Shared (1.052 to 1.139). Sharing cuts much more hidden-state work than elapsed time. Detection, extraction, transfers and preservation of the answer pixels are common to both.

## Scope and checks

The public [C³ collection](https://github.com/nlpdata/c3/tree/1f41682ebb684d63afe7c583c8f38e137fc8a826) contains 11,869 training questions across both files. Layout, unique-answer and duplicate checks left 9,874. Thirteen missing lines and four overflows left 9,857 training questions. The [selection](roster.json) kept 1,819 of 3,892 test questions after removing 429 layout failures, 1,259 repeated training questions, four matching training windows and 381 questions overlapping an earlier assessment. This filtered, paired-print measure cannot be compared directly with a published text score on the full test set. Individual C³ inputs, labels, answers and states remain local.

[Training views](course.json) · [All predictions](write.json) · [Original ink check](seal.json) · [Timing](timing.json) · [Scores](result.json) · [Independent recount](recount.json) · [Lean checks](proof.json)

On eight separate [authored questions](notices.json), the [stream check](exchange.json) recovered every source and answer exactly from all 32 saved sheets. Shared got 8/16 correct on ordinary pages and 10/16 on enlargements. It chose Friday for the rescheduled library work, then incorrectly allowed borrowing on that day. Compare the [first reply](notices/1-1-standard/answer.png) and the [second reply](notices/2-1-standard/answer.png) with the [original notice](notices/2-1-standard/page.png). Reopening preserved the error as well as the success.
