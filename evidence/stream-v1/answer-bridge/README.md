# Can a reader carry a fact across two pages?

Both new fits more than doubled the number of printed problems with two correct answers. The simpler fit solved 74 of 128, the fit with an extra assignment loss 75, and the starting reader 33. Each new fit also lost at least 28 exact answers on an earlier English test. Both missed the requirement for use across tasks.

[Study plan](protocol.md) · [Sources](source.md) · [Ink and assignment laws](law.md) · [Experimental code](../../../research/answer_bridge/) · [Results](result.json) · [Recount](check.json)

## Two readings without answer options

A first question names a fact on one page. Its answer becomes a strip of glyphs in a second question. The reader must then pick a quotation or a number on a new page shared with another question. The software inserts the marks in the indicated position and sends the resulting question without the first page or a text transcript. It preserves drawings even if it cannot name them. Only the prepared questions and pages are given at each step.

The [MuSiQue](https://aclanthology.org/2022.tacl-1.31/) development sample contains 128 two-step examples in 64 pairs. The study supplies the two supporting passages, a distractor and a slot in a question template. It does not test finding the supporting pages or planning the two questions. First questions and both pages in the printed arm are rendered images. The second template is typeset around the returned strip. The typed arm uses the same cases.

| Question and fit | Cases | First | Final | Both | Exchanged | Given | Direct |
|---|---:|---:|---:|---:|---:|---:|---:|
| Printed · Incoming | 128 | 66 | 51 | 33 | 21 | 59 | 34 |
| Printed · Separate | 128 | 97 | 88 | 74 | 53 | 89 | 72 |
| Printed · Paired | 128 | 97 | 89 | 75 | 53 | 90 | 72 |
| Typed · Incoming | 128 | 66 | 50 | 34 | 22 | 59 | 34 |
| Typed · Separate | 128 | 98 | 86 | 73 | 52 | 88 | 72 |
| Typed · Paired | 128 | 98 | 87 | 74 | 52 | 89 | 73 |

First and final each count exact answers. Both requires the two on the same case. Exchanged inserts the partner’s actual reply into the recipient’s template. Given inserts the published intermediate answer after free replies are frozen. Direct asks the original question on all three passages together, without the supplied decomposition. For the final answer, any published alias is acceptable. Comparison normalises case, Unicode compatibility and nonword separators. All refusals and failed reads remain in the denominators.

In the Paired fit, 14 of the 89 correct final answers followed an incorrect first reply. When the correct intermediate replaced every reply, four errors disappeared and three correct final answers were lost. Swapping in a different reader output from the partner was more disruptive. It cost 38 correct answers and restored two. These changes test sensitivity to the insert. They do not establish that every success required it. In 119 of 128 cases at least one component used the publisher’s structured relation marker. Only nine lacked it.

## What crossed the page boundary

| Fit | First returned | Final returned | First failed to run | Final failed to run | Only final right | Changed on exchange | Recovered with correct insert | Lost with correct insert |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Incoming | 122 | 88 | 0 | 6 | 18 | 83 | 13 | 5 |
| Separate | 128 | 127 | 0 | 0 | 14 | 64 | 4 | 3 |
| Paired | 128 | 127 | 0 | 0 | 14 | 65 | 4 | 3 |

The table concerns printed inputs. A declined answer is not returned. A camera failure, insertion failure or missing bridge prevents execution. Changed counts a change in the final EQG packet or in its presence. Even an exact final answer can follow an incorrect first step.

| Comparison | Printed gains / losses | Printed points and 95% CI | Typed points and 95% CI |
|---|---:|---:|---:|
| Separate vs Incoming, both | 46 / 5 | 32.03 [22.66, 41.41] | 30.47 [20.31, 39.84] |
| Paired vs Incoming, both | 47 / 5 | 32.81 [23.44, 42.19] | 31.25 [21.09, 40.63] |
| Paired vs Separate, both | 1 / 0 | 0.78 [0.00, 2.34] | 0.78 [0.00, 2.34] |
| Incoming, final vs exchanged | 35 / 5 | 23.44 [14.84, 32.81] | 21.88 [13.28, 30.47] |
| Separate, final vs exchanged | 37 / 2 | 27.34 [19.53, 35.16] | 26.56 [18.75, 34.38] |
| Paired, final vs exchanged | 38 / 2 | 28.13 [20.31, 35.94] | 27.34 [19.53, 35.16] |
| Incoming, given vs final | 13 / 5 | 6.25 [−0.02, 13.28] | 7.03 [0.78, 13.28] |
| Separate, given vs final | 4 / 3 | 0.78 [−3.13, 4.69] | 1.56 [−2.34, 5.47] |
| Paired, given vs final | 4 / 3 | 0.78 [−3.13, 4.69] | 1.56 [−2.34, 5.47] |
| Incoming, final vs direct | 32 / 15 | 13.28 [2.34, 24.22] | 12.50 [2.34, 22.66] |
| Separate, final vs direct | 28 / 12 | 12.50 [3.13, 21.88] | 10.94 [0.78, 20.31] |
| Paired, final vs direct | 28 / 11 | 13.28 [3.91, 22.66] | 10.94 [0.78, 20.31] |

Intervals resample the 64 pairs together within each contrast, 10,000 draws with PCG64 seed 30270420. The two members use the same order of the two passages on the second page. Estimates concern these fits, conditional on the sampled population. The contrasts are correlated.

### Without a structured relation marker

| Question and fit | Cases | First | Final | Both | Exchanged | Given | Direct |
|---|---:|---:|---:|---:|---:|---:|---:|
| Printed · Incoming | 9 | 5 | 6 | 4 | 0 | 6 | 3 |
| Printed · Separate | 9 | 6 | 8 | 6 | 5 | 8 | 7 |
| Printed · Paired | 9 | 6 | 8 | 6 | 5 | 8 | 7 |
| Typed · Incoming | 9 | 5 | 6 | 4 | 1 | 6 | 3 |
| Typed · Separate | 9 | 6 | 8 | 6 | 5 | 8 | 7 |
| Typed · Paired | 9 | 6 | 8 | 6 | 5 | 8 | 7 |

### With the published `>>` notation in either question

| Question and fit | Cases | First | Final | Both | Exchanged | Given | Direct |
|---|---:|---:|---:|---:|---:|---:|---:|
| Printed · Incoming | 119 | 61 | 45 | 29 | 21 | 53 | 31 |
| Printed · Separate | 119 | 91 | 80 | 68 | 48 | 81 | 65 |
| Printed · Paired | 119 | 91 | 81 | 69 | 48 | 82 | 65 |
| Typed · Incoming | 119 | 61 | 44 | 30 | 21 | 53 | 31 |
| Typed · Separate | 119 | 92 | 78 | 67 | 47 | 80 | 65 |
| Typed · Paired | 119 | 92 | 79 | 68 | 47 | 81 | 66 |

## What the fits saw

Earlier reading materials included 1,059 SQuAD IDs on the publisher’s exclusion lists. The broader inventory matched 1,098 SQuAD, 1,110 Natural Questions and one English MLQA exclusion by normalised question wording. Our earlier Natural Questions files use MRQA identifiers, so zero shared identifiers there does not establish separation. The new work screens the words and passages. Earlier weights still reflect their original training.

Of the 1,252 two-step development records we removed 746 for a question match, 134 for at least 47 consecutive normalised characters in common with an earlier passage, and 15 for print coverage. That left 357. Requiring distinct component IDs and passages left 222 before choosing 64 pairs by the fixed order. Among 14,376 two-step training records, six failed the length or span checks, four matched a development question and 30 matched development passages. Both new fits excluded **all 357** eligible development records from their course by question wording and passage runs. This restriction applies to the corpora we could screen.

The [earlier reader](../return-value/) supplied the same 26,678,215 trainable parameters for both runs. Each saw 14,336 training records, each in three presentations per pass. These were the first question, the filled second question, and the original question on the combined passages. Each ran 3 passes interleaved with 3,050 update batches from the earlier course. Both received the same schedule of 10,668 updates. Only Paired added the loss that favours matching both marked answers to their own questions. Neither method was offered choices in the free readings.

The first [rehearsal check](preflight.md) stopped before a fit. After the correction, we reset every trial update and verified that the two runs used identical starting tensors and batch plans. The two board readings covered 95.9 and 94.7 kJ respectively, including other use of the device in those intervals. They omit the host. We kept both terminal states. A separate recount verified the replies from the image archives and reproduced all 48 intervals.

The Separate and Paired update loops took 323.7 s and 317.0 s on one RTX 4090 D. Peak allocated memory was 9.63 and 9.63 GiB. The shared evaluation on one CPU core took 691.9 s for the free comparisons, 163.4 s with supplied intermediate answers and 1075.1 s for the earlier tasks. These are collection times across all three fitted states.

## Earlier tasks and decision

| Earlier pictures | Cases | Incoming | Separate | Paired |
|---|---:|---:|---:|---:|
| English | 256 | 105 | 76 | 77 |
| Numerical | 1,152 | 991 | 988 | 993 |
| Chinese | 248 | 189 | 190 | 189 |

The limit was three percentage points of loss on each earlier group. English lost 11.33 points with Separate and 10.94 with Paired. Chinese and the earlier numerical questions met the limit. The starting reader stays available with the [strip editor](../question-desk/). The data support training on the multi-step examples. They give little evidence for an additional benefit from assigning two replies together.

The [original source](https://github.com/StonyBrookNLP/musique) is credited to Trivedi and colleagues under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This study changes presentation, grouping, whitespace and distractors. It uses the answerable training and development releases. Source text, fitted states and individual answers stay local. See the [earlier coverage](population.json), [training course](course.json), [first fit](separate.json), [second fit](paired.json), [free answer seal](freeze.json) and [given-answer control](oracle.json).
