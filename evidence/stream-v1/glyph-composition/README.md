# A compact writer can copy the drawings and still reverse their order

[Question design](questions.md) · [Training](fit.md) · [Assessment](assessment.md) · [Joint release](writing.json) · [Results](result.json) · [CPU comparison](reply-time.json)

Two writers learned to assemble answers from an illustrated page. One received credit for each way of emitting the same visible strip (Combined). The other learned a single alignment (First). Both used [the same training material](training.md), with 129,440 requests presented eight times. Each fit made 26,976 updates on an RTX 4090 D and processed 479,735,000 marks. [Combined](combined.json) took 432.1 s and [First](first.json) took 405.2 s. Each writer has 1,516,966 learned parameters and a 6,077,248-byte checkpoint. An application also needs the visual input system and page source. The two files of the [book index](inputs.json) alone occupy 323,449,728 bytes.

## Following an illustrated question

The new sample includes 37 development and 91 test families with at least one requested drawing outside the training edition. Each question asks for two drawings in one of two orders, in English or Chinese. Every question has an ordinary and a substituted page. The comparison with the [larger writer](../page-encoder/writing/library/singles/refinement/) uses the same inputs. Credit requires the initial character, its tone-marked reading, both original drawings in the requested order and a valid, naturally stopped answer. Intervals below resample whole families.

| Page | Combined | First | Larger writer | Difference from larger, percentage points (95% interval) |
|---|---:|---:|---:|---:|
| Development, original | 109/148 | 109 | 128 | −12.8 (−24.3 to −2.0) |
| Development, substituted | 112/148 | 109 | 129 | −11.5 (−21.6 to −2.0) |
| Test, original | 262/364 | 242 | 325 | −17.3 (−22.8 to −12.1) |
| Test, substituted | 261/364 | 246 | 325 | −17.6 (−23.1 to −12.4) |

On the original test pages Combined returned the name 364 times, the tone 358 times and two pictures 363 times. It returned the requested pictures in order 276 times and in reverse 66 times. The larger writer had 325 ordered and 13 reversed replies. All four questions were correct for 31/91 families with Combined and 58/91 with the larger writer. Combined handled both orders in 61/91 English pairs and 45/91 Chinese pairs. Among the 46 test families whose titles were absent from the training set, the respective strict totals across languages were 127/184 and 160/184 for Combined and the larger writer. The strict test leaves the accuracy of the complete historical explanation open.

## Dictionary answers and retrieval

On 2,048 constructed development questions, Combined wrote 1,906 exact visible answers with a stop. First wrote 1,881. The difference was 1.22 points (−0.87 to 3.22). All expected answers were physically expressible. Combined wrote 397/399 single records, 602/664 pairs, 558/599 fields, 263/299 series and 86/87 formations. These totals include 135/167 Hanziyuan, 409/468 glyph-origin, 220/224 English-history and 233/243 English-formation source memberships. A request may include several sources. The [overlap screen](dictionary.json) found no shared head or family in the indexed dictionary training rows. It found 683 repeated questions and 164 shared drawings. For the 1,365 question wordings outside the screen, Combined wrote 1,259 exact replies. Thirty-four requests shared a family with the new illustrated comparison above. A comparison that changes decoding alone, giving each address a separate vote, gained one dictionary answer and changed none of the illustrated grades.

The earlier retrieval comparison starts with 1,024 questions, including 107 that did not open a page. Combined received 645 credits on supplied pages and 620 after retrieval under the earlier scoring rule. The earlier guided writer received 477 and 417. The gain after retrieval was 19.8 points (14.2 to 25.6). These are familiar questions and the guided baseline differs from the larger writer in the table. The [two](primary-generation.json) [archives](earlier-generation.json) preserve 16,384 conditions including every missing page. The [grade receipt](grading.json) ties them to the checked ledger.

The compact writer failed both preregistered comparisons. It missed practical parity on illustrations and the experiment found no reliable gain from grouping equivalent strips. Keep the working reader. The dominant illustration failure concerns the association between a stage in the question and an address in the page. Both drawings frequently appear in the answer.

## A faster way to serve the same answer

The standalone count is 2,566,486 entries including 908,352 for the camera, 132,480 for its projection and 8,688 for title selection. We also measured reuse of optical data and [intermediate states](../../../equisymbol/strip_memory.py) without changing any of the decisions above. In three alternating warm passes on one CPU core, the median time for 48 complete replies fell from 51.803 to 3.497 seconds, a factor of 14.81. Individual request medians fell from 1,061.9 to 75.3 milliseconds. The fixed workload comprised 32 lookups, eight supplied illustrated questions and eight dictionary questions. All 288 answers, paths, page choices and stops agreed. The largest difference in an action probability was 0.00001464. This optimization applies to this writer and this comparison with its uncached execution.
