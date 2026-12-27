# The order of the requested pictures

The question in this example asks for the oracle-bone form of 馬, then the bronze form, and a short explanation. The original answer [returned the two drawings in reverse](../page-budget/examples/). The new control quotes only the drawings. It corrected the order. In a second reading of the glyphs the language model wrote **horse**.

[![The atlas reader returns oracle bone followed by bronze](browser/horse/screen.png)](browser/readback/screen.png)

[Try the CPU reader](../../../models/glyph-stream/named-drawings/) · [Saved EQG](browser/horse/answer.eqg) · [Follow-up](browser/readback/screen.png) · [Missing form](browser/missing/screen.png) · [Credits for each drawing](specimens.json)

## Same character, opposite instructions

We asked for each of two orders in English and Chinese, 192 questions in total. The same visual language model chose the heading for the general writer and both versions of the small sequence reader. The latter reads a pictured request and copies selected atlas rectangles. The heading must also be right. General can give prose with its illustrations. The score ignores prose but requires the right pictures, order and stop. The 48 headings, their artwork and these sentence frames were withheld from the new fit. The same names can recur. The language backbone has separate training and the public atlas has been used in earlier research.

| Method | English exact /96 | Both orders /48 | Chinese exact /96 | Both orders /48 |
| --- | ---: | ---: | ---: | ---: |
| General | 43 | 14 | 31 | 4 |
| Best path | 25 | 12 | 69 | 33 |
| Summed paths | 25 | 12 | 69 | 33 |
| Correct page supplied | 48 | 24 | 96 | 48 |
| Supplied page, second photograph | 76 | 38 | 96 | 48 |

In Chinese the new reader gained 29 pairs and lost none. The change was +60.4 percentage points (95% interval +45.8 to +75.0). In English it gained seven and lost nine, −4.2 points (−20.8 to +12.5). The intervals use 10,000 paired draws of character headings. The [two-language requirement](protocol.md) failed. Summing paths provides a check against discarded probability. There was no measured advantage over the best path on these pairs.

The 8B model opened the intended character on 59 of 96 English and 69 of 96 Chinese questions. Even with correct headings, the first English images fell below the minimum 36 pairs. A second serif photograph with changes in angle and image quality raised the count to 38. That comparison alone cannot isolate the cause. Rotating labels and pictures together preserved the answer in every case. Erasing all captions or withholding a requested picture produced no false returns on these checks.

## What was measured

The [final fit](fit.json) used 247,139 trainable parameters. The median incremental time for reading names and binding a page was 10.9 ms. It omits the 8B heading step. The general writer took a median 2.15 seconds for the entire request, including opening the heading and writing any prose. These are different computations. The measurements do not establish an end-to-end speedup.

The first attempt saved the first general response before the verifier compared a tuple of credits to its JSON list. In checking this I found that the output sheet and the atlas plate also have different file names. The [correction](https://github.com/lachlanchen/EquiSymbol/commit/46b9fa52) checks saved credits and the original reference image. We retained that exact first response by digest and excluded only its unavailable external timing. The other 191 responses and all sequence decisions then ran with the same checkpoint. The main execution costs exclude startup of the interrupted process.

The independent audit checked all 384 sequence lattices. Its maximum absolute difference from the production calculation was below 6 × 10⁻¹⁵. The [browser test](browser.json) also exercised a picture, a glyph packet and token IDs for one request. The resulting packets were identical. The dense table check used the separate **Fine print** control. All these examples were selected for diagnosis. They are outside the 48-heading estimate.

[Questions and reservation](reservation.json) · [Training data](data.json) · [Output digests](answers.json) · [Counts](result.json) · [Case ledger](hits.jsonl.gz) · [Independent audit](audit.json) · [Proof](theory.md) · [Implementation](../../../research/named_drawings/)
