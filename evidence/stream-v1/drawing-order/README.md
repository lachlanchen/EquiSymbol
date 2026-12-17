# The order of two drawings depends on the wording of the question

[Study](protocol.md) · [Training](training.md) · [Geometry](theory.md) · [Outputs](freeze.json) · [Readback](readings.json) · [Estimates](decision.json)

Predicting the future illustrations in a supervised reply did little to help this compact writer generalize. Plan and simple continued training each answered all four reworded questions on **12 of 128** ordinary pages. The larger writer succeeded on 102. When we substituted drawings and asked again, the counts were 12, 12 and 106. None of the four compact continuations qualifies to replace the larger writer. The deployed Book desk retains its original weights.

Plan produced 312 answers with two drawings on the 364 ordinary test questions. It put the right pair in the requested order 203 times and in reverse 71 times. The larger writer did so 346 and five times. The compact writer could still identify the entry. Its replies contained the right character 356 times and an accepted tonal reading 352 times.

## Four questions about one article

A family earns credit only if all four answers start with the head character and include an accepted tonal reading, the two requested illustrations in order and a valid natural stop. We use both English and Chinese and ask about the illustrations in both orders. This score leaves the historical explanation ungraded. The 128 articles comprise 37 development and 91 test families from the earlier experiment. The independent unit is the family. Only the wording is new.

| Question and page | Plan | Rehearse | Optical | Bag | Initial | Larger |
|:--|--:|--:|--:|--:|--:|--:|
| New, ordinary | 12 | 12 | 12 | 17 | 17 | 102 |
| New, substituted | 12 | 12 | 12 | 15 | 14 | 106 |
| Earlier, ordinary | 42 | 57 | 46 | 43 | 48 | 78 |
| Earlier, substituted | 42 | 57 | 45 | 44 | 48 | 78 |

Plan minus the comparison on **new questions**, in percentage points with 95% paired intervals. We resample whole families within the two original splits, 10,000 times per layout. Each claim needs a lower limit above zero on both pages.

| Change in training | Ordinary | Substituted |
|:--|--:|--:|
| Predict the future drawings, relative to Rehearse | 0.0 (−5.5 to 5.5) | 0.0 (−5.5 to 5.5) |
| Predict the requested order, relative to Bag | −3.9 (−8.6 to 0.8) | −2.3 (−7.0 to 2.3) |
| Use equal distances, relative to Optical | 0.0 (−3.1 to 3.1) | 0.0 (−3.1 to 3.1) |
| Continue training, relative to the initial writer | −3.9 (−8.6 to 0.8) | −1.6 (−4.7 to 1.6) |

## Individual answers

Each development row has 148 questions and each test row 364. Initial is the [existing compact writer](../glyph-composition/). The larger writer saw exactly the same page in each comparison.

| Wording | Sample | Page | Plan | Rehearse | Optical | Bag | Initial | Larger |
|:--|:--|:--|--:|--:|--:|--:|--:|--:|
| New | Dev | ordinary | 70 | 70 | 79 | 75 | 76 | 141 |
| New | Dev | substituted | 73 | 70 | 80 | 73 | 74 | 142 |
| New | Test | ordinary | 193 | 176 | 197 | 193 | 198 | 344 |
| New | Test | substituted | 195 | 181 | 196 | 195 | 194 | 346 |
| Earlier | Dev | ordinary | 85 | 99 | 87 | 92 | 109 | 128 |
| Earlier | Dev | substituted | 84 | 101 | 93 | 91 | 112 | 129 |
| Earlier | Test | ordinary | 228 | 254 | 240 | 215 | 262 | 325 |
| Earlier | Test | substituted | 228 | 253 | 240 | 219 | 261 | 325 |

The next table separates producing two illustrations from putting the requested pair in the right order. It uses the 364 new test questions on the ordinary pages. The last two columns count families where both directions succeeded in one language, out of 91.

| Writer | Head | Tone | Two | Ordered | Reversed | English | Chinese |
|:--|--:|--:|--:|--:|--:|--:|--:|
| Plan | 356 | 352 | 312 | 203 | 71 | 36 | 29 |
| Rehearse | 358 | 354 | 322 | 194 | 71 | 38 | 28 |
| Optical | 358 | 351 | 316 | 209 | 73 | 33 | 29 |
| Bag | 354 | 347 | 324 | 209 | 83 | 44 | 29 |
| Initial | 362 | 347 | 326 | 209 | 74 | 42 | 29 |
| Larger | 364 | 364 | 362 | 346 | 5 | 85 | 78 |

## What else the writer retained

The dictionary test scores visible exact answers with a valid stop on 2,048 development questions. The earlier illustrated task tests name, reading and illustration on 1,024 questions, first with the page and then using the title selector. All counts include failures to retrieve a page. The Guided comparison for retrieval scored 417.

| Writer | Dictionary | Supplied | Retrieved | Dictionary change from Initial (points) | Retrieval change from Guided (points) |
|:--|--:|--:|--:|--:|--:|
| Plan | 1912 | 626 | 592 | 0.3 (−0.8 to 1.5) | 17.1 (11.5 to 22.9) |
| Rehearse | 1914 | 655 | 627 | 0.4 (−0.5 to 1.3) | 20.5 (14.9 to 26.3) |
| Optical | 1921 | 616 | 582 | 0.7 (−0.3 to 1.8) | 16.1 (10.7 to 21.7) |
| Bag | 1903 | 605 | 580 | −0.1 (−1.3 to 1.1) | 15.9 (10.4 to 21.5) |
| Initial | 1906 | 645 | 620 | — | — |

## Interpretation

The [mathematical result](theory.md) concerns a predictor with small error before the first mark. Its separation of two possible orders does not ensure the subsequent sequence of marks will follow that order. Here we found no paired advantage for anticipation over rehearsal, for ordered over unordered prediction or for equal distances over optical features. These are separate comparisons of training objectives. The larger writer differs in both capacity and training history.

All four continuations retained dictionary answers and improved retrieval over the early Guided comparison under the specified criteria. All four missed the 80% individual-answer requirement and the required margin against the larger writer. The [26,624 replies](freeze.json) took 568 seconds on one 4090 D, with a board counter increase of 55.94 kJ. The complete visible replies and keys remain local. The aggregate check covers 6,144 input records and includes earlier outputs on the unchanged tasks. Names here refer to trained writers. No experiment here certifies general historical reasoning.
