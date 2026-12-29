# Two questions about the same printed page

**The best reader of a short passage was the earlier one.** Transfer located both answers on 51 of 96 Chinese paragraphs when given typed text. The reader printed that text internally. The same result held on a regular grid of pictures. The reader found both answers on 21 pages in proportional print and 19 in a smaller JPEG, counting fresh gains as well. The more recent Navigate reader did not complete the pair of questions on any of these presentations. Its search over collections of short passages did not transfer well to reading an entire article.

## Same source, different picture

We used two different questions for each simplified Chinese paragraph from [CMRC 2018](https://github.com/ymcui/cmrc2018), with credit to the dataset contributors. A paragraph accompanied each question independently. The [earlier Traditional Chinese source](../press-test/reservation.json) supplied only 27 eligible articles against a minimum of 64. We did not score those. The [replacement study](protocol.md) uses development material already familiar to the project. The contextual reader has also seen CMRC training questions. These results measure the cost of a change in presentation on a repeated collection.

| Model and input | Both available | Both correct | Correct questions | Ordered F1 |
|---|---:|---:|---:|---:|
| Transfer, typed or grid | 95 | 51 | 135 | .933 |
| Transfer, serif | 33 | 21 | 76 | .823 |
| Transfer, reduced JPEG | 35 | 19 | 75 | .819 |
| Navigate, typed, glyph stream or grid | 96 | 0 | 10 | .502 |
| Navigate, serif | 33 | 0 | 3 | .272 |
| Navigate, reduced JPEG | 35 | 0 | 0 | .105 |
| Ink, serif | — | 55 | 144 | .909 |
| Ink, reduced JPEG | — | 51 | 140 | .912 |

The first two counts are out of 96 articles, the third out of 192 questions. Availability requires a detected site for every non-space mark in each of two accepted answers. Even then, an extra mark can interrupt a quotation. Correctness requires every returned crop centre to lie in the consecutive assigned advances exactly once after removing whitespace. We verified both the glyph stream and the display against the original pixels. This address test alone does not guarantee legibility of each crop. On typed input and anonymous EQG the Navigate answers matched on all 192 calls. Input agreement can preserve a wrong answer.

Ink is an 8B visual writer. It had to spell and finish the answer. It could satisfy this requirement without pointing to the source. F1 compares ordered positions for quotations, normalized spelling for written answers. The answer files, names, original wording and positions remain in local storage.

## What failed

On the typed Transfer pairs, changing to the serif page gained three and lost 33 (a loss of 31.25 percentage points, article-paired 95% interval 20.83 to 41.67). JPEG gained four and lost 36 (loss 33.33 points, 22.92 to 44.79). A missing centre affected 171 of 1,670 first-answer positions in serif and 158 after JPEG encoding and resizing. [Relearning the visual input](../reading-refocus/protocol.md) tests one possible repair. On typed input the Navigate reader failed to identify the answers even though all required marks were present. A separate language decision is necessary.

## Scope and accounting

The first CPU run finished the 768 Transfer calls before restoration of the second reader requested a preflight record from the wrong stage. No Navigate reply had been issued. We retained the complete Transfer files, checked their digests and recovered the preflight reference from the fitted state. The [two CPU records](native.json) include the original service cost. They lack the original Transfer load time. The second worker checked restoration and issued the 960 remaining calls. The [companion](write.json) used one RTX 4090 D for 384 responses. Comparing those raw wall times would conflate the methods and the devices.

[Source](reservation.json) · [Original response checks](seal.json) · [Scores and article intervals](result.json) · [Recount from publisher positions](review.json) · [Programs](../../../research/press_test/)
