# Which came first, the name or the date?

A model with **79,170 learned parameters** reads a photographed encyclopedia page and a question presented as glyphs. It answers with two strips cut from the page. A question about a year should return the year first and the printed heading second. A question about the heading reverses that order. Either field can be refused. [Run the reader](../../../../../../models/glyph-stream/pairs/).

The main difficulty changed with the words. For the familiar English date question the reader located both fields in order for **273 of 315** test subjects. For “When was X born?” the count fell to **zero**. In 273 cases the reader found both fields and gave the name first. Moving the two predictions onto one printed line cannot by itself correct such a swap.

## What was learned

We selected full leaves with a printed heading and a four-digit year from the [Britannica study](../). Pages connected by a shared admitted surname or full name stay in the same split. The 673 training pages contain 1,385 subjects. The 150 development and 169 test pages contain 292 and 315, in 140 and 165 connected components. The questions use full names in given-name-first order and the headings use the book's inverted order. A different name, supplied in the same split, tests refusal. All page failures remain in the denominators.

The [visual model](method.md) compares the question against the complete measured page. The document and the question pass through the same shape encoder. Its answers are physical addresses. The head sees no text labels, PDF fields or biography list. The [adjusted phase camera](../baseline/protocol.md) is a separate 34,276-parameter filter. The two blocks together have 113,446 learned parameters. Counts exclude fixed printed inputs, code, activations and runtime dependencies.

We trained two instances from identical initial weights on one RTX 4090 D each. Both had 33,240 updates, 132,960 question presentations and 24 passes over the people. The [independent run](independent.json) used 789.4 training seconds, the [grouped run](grouped.json) 793.8. Both peaked at 2,407,853,568 allocated GPU bytes. Whole-board counters increased by 102.26 and 87.77 kJ respectively while the two runs were active. These intervals include other board work. The only training change was the [factor on a common line](../../../binding/), which adds no parameters. We decoded both models with and without that factor.

## Results on the complete pages

A correct answer needs both intervals in the requested order. Each rectangle must contain the relevant midline and reach 0.5 overlap in both horizontal and area IoU. The strict check adds every heading and digit centre and excludes other characters on that line from the date. This still measures where ink came from. No transcription was graded.

| Test of the independent model | Development | Test |
| --- | ---: | ---: |
| Familiar wording, both fields | 972/1,168 | 1,092/1,260 |
| Same, strict centres | 936/1,168 | 1,068/1,260 |
| Same subject answered in both orders | 486/584 | 546/630 |
| Correct double refusal on absent subjects | 1,164/1,168 | 1,256/1,260 |
| Name erased, both fields | 0/1,168 | 0/1,260 |
| Entire question erased, both fields | 0/1,168 | 0/1,260 |
| Camera admitted both intervals | 976/1,168 | 1,100/1,260 |
| Familiar wording, year unseen in training | 76/96 | 88/96 |
| Changed wording, both fields | 726/1,168 | 818/1,260 |
| Changed wording, strict centres | 699/1,168 | 800/1,260 |
| Changed wording, both orders | 242/584 | 273/630 |

Four questions per subject contribute to each positive wording condition. One English and one Chinese pair were familiar, one pair per language new. Giving the connected components equal weight yields 82.4% and 86.9% on familiar requests. Removing the name but preserving the rest of the ink and length reduces the score by 83.2 and 86.7 percentage points, with 95% paired intervals [75.9, 89.7] and [81.0, 91.7]. The result addresses this edition, these enrolled people and these question forms.

| Changed form | Development | Test |
| --- | ---: | ---: |
| When was X born? | 0/292 | 0/315 |
| How is X listed? | 241/292 | 272/315 |
| X生于哪一年？ | 242/292 | 273/315 |
| 哪一条是X的名字？ | 243/292 | 273/315 |

The English date wording accounts for all 242 and 273 cases in which both fields were returned in reverse. The range of phrasings is too small to estimate performance in either language generally.

## Did shared lines help?

| Training / decoding | Familiar both orders, development | Test | Test intact requests | Test absent |
| --- | ---: | ---: | ---: | ---: |
| Independent / independent | 486/584 | 546/630 | 1,092/1,260 | 1,256/1,260 |
| Independent / grouped | 486/584 | 548/630 | 1,096/1,260 | 1,256/1,260 |
| Grouped / independent | 486/584 | 546/630 | 1,094/1,260 | 1,255/1,260 |
| Grouped / grouped | 486/584 | 546/630 | 1,094/1,260 | 1,260/1,260 |

The [specified comparison](protocol.md) used both role orders for the same subject, grouped training and decoding against independent training and decoding. The difference was zero in both splits. Intervals from 10,000 paired resamples of complete components were [0, 0] and [−0.94, 0.92] percentage points. The refusal differences were 0 and +0.32 points. Neither split showed the required gain. The independent reference met the operational checks for an optional reader. The general span reader is unchanged.

## Evidence

The [course](streams.json), [jobs](jobs.json) and [predictions](freeze.json) precede the [score audit](verified.json), [grades](result.json) and [independent recount](recount.json). There were 19,424 logical questions and 16,810 distinct page–question pairs. The audit checked 12,001,577,896 finite scores and 3,889,939,840 excluded positions, 67,240 decisions and every unique returned interval against its original page. The largest recorded marginal discrepancy was below 0.000002. The source pages, subject records and corresponding output strips remain private. Further evaluations on these pages are repeated comparisons.
