# How much of a missing word can its neighbours supply?

A picture of the surrounding paragraph helped the [page model](../) restore individual characters and groups of up to four in one pass. Its interpreter recovered **2,151 of 3,072 gaps** from standard printing and **2,042 of the same gaps** from text shaped in context. When the surrounding pictures appeared in reverse order, the counts fell to 55 and 51. White paper at the same positions yielded no complete gap. The model knew the locations and lengths of all eight gaps in a paragraph.

[Original design](protocol.md) · [Paragraph register](roster.json) · [Outputs before scoring](freeze.json) · [Primary results](result.json) · [Confidence check](readback/design.md) · [Detailed scores](readback/result.json)

## Two ways to print the same paragraph

The sample retained 32 paragraphs in each of 12 development collections, after removing the monitoring windows and their immediate neighbours. The three windows in a thirteenth collection, early books, were all excluded. The design does not rule out previously encountered books or repeated passages in the training data. The two renderings use the same questions. Composing a script can change the number of visible cells, so each tested gap had to have a unique mapping back to the same source positions. Neighbouring forms can preserve contextual cues.

| Exact recovery | Standard | Composed | Per rendering |
|---|---:|---:|---:|
| Single character gap | 1,236 | 1,196 | 1,536 |
| Two consecutive characters | 520 | 498 | 768 |
| Four consecutive characters | 395 | 348 | 768 |
| All eight gaps in the paragraph | 95 | 61 | 384 |
| Individual hidden characters | 4,339 | 4,137 | 6,144 |
| Individual characters when left visible | 6,118 | 6,004 | 6,144 |

The improvement in complete gaps over reversing the surrounding pictures was 68.23 percentage points (95% interval 66.70 to 69.76) for standard printing and 64.81 points (63.22 to 66.37) for composition. Intervals resampled paragraphs within collection, retaining all eight gaps in each draw. Standard printing alone recovered 155 gaps, composition alone 46. The collection scores varied from 71/256 on Chinese Wikipedia to 245/256 on stories with standard printing. The corresponding results with composition were 69/256 and 241/256. These collections differ in language, vocabulary, repetition and subject matter.

## When to offer a name

The [canvas](http://127.0.0.1:8180/canvas) starts with a score threshold of 0.8. For a complete proposed spelling every mark must clear it. All images survive a declined reading. The [separate check](../../../../research/audit_stream_fill_names.py) kept that cutoff fixed.

| Hidden material at 0.8 | Standard | Composed |
|---|---:|---:|
| Named characters, of 6,144 | 3,591 | 3,290 |
| Wrong among those named | 67 | 78 |
| Entire gaps offered, of 3,072 | 1,819 | 1,670 |
| Wrong among gaps offered | 22 | 25 |
| Named ideographs, of 1,805 | 287 | 269 |
| Wrong among those ideographs | 10 | 6 |

The two printings both offered a complete answer on 1,636 gaps. They agreed on 1,631. **Ten of those shared answers were wrong.** Selectivity is especially important for ideographs. With every name displayed, the two readings were correct on just 649 and 650 of 1,805 hidden positions in U+3400 to U+9FFF. At 0.8 about five of every six of these positions received no name. The table measures one reader on known kinds of masked text. A score on unfamiliar, edited or historical ink has no such guarantee.

## An actual picture boundary

All 768 pages went through the [CPU image path](../../../../radial/stream_page_fill.py). Erasure preceded optical encoding. Replacing the concealed cells with other pictures before erasure had no effect on the returned stamps. A separate interpreter received only the saved greyscale PNG. The [replay](../../../../research/replay_stream_page_fill.py) checked all 49,152 predictions, including the three other conditions at each site, and reconstructed the page from both the displayed image and the EquiSymbol packet. All **261,721 unmasked cells** kept their original dimensions and pixels. No predicted stamp was all white. An exact recovered spelling need not be a legible drawing.

The emission run took 2,258.1 seconds on one CPU core including controls, packaging and repeated verification. The ordinary hidden pass took 508.7 seconds across 768 pages. Separate spelling calls across all four conditions took 3.48 seconds. These measurements exclude training and should not be used as timings for an interactive click.
