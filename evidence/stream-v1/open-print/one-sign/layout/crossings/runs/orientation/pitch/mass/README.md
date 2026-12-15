# Whole signs and compressed pairs

A dark region dominated by a single connected component can be a dense glyph. It can also be a line connecting two glyphs. We [tested](protocol.md) whether measuring that distinction at full resolution could preserve isolated signs while separating a line into the original, ordered pictures. A second change raises the confidence needed to cut a nearly square image. Both changes operate inside the camera on its own proposals. No user crop, name or character code is supplied.

## The tradeoff

The combined rule (Mass) stopped both of [Pitch's](../) false line decisions on 312 ordinary pages. It kept every other decision on 490 paragraphs and 956 book entries. It still missed the single-sign requirement on both sets of unassigned outlines, and completed 49 of the required 54 original book regions. Only the combined rule could qualify. It remains experimental.

The [input record](inputs.json) adds 1,024 distinct, previously unused outlines to three reused panels. These come from [HUST-OBC](../../../../../../../../heritage/oracle/sources.md) and have no supplied reading. A complete line needs the right number and order, physical coverage of each mark and limited foreign ink, under the [original criteria](../../../design.md). The extra single, pair and sequence pictures are composed from the new outlines. They are not photographs of full inscriptions.

| Source | Layout | Cases | Page | Pitch | Square | Ink | Mass | Mass gains / losses vs Pitch |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Original | Single | 768 | 758 | 758 | 758 | 758 | 758 | 0 / 0 |
| | Pair | 768 | 166 | 737 | 737 | 737 | 737 | 0 / 0 |
| | Compressed pair | 768 | 61 | 754 | 707 | 755 | 708 | 1 / 47 |
| | Variable widths | 564 | 6 | 458 | 458 | 459 | 459 | 1 / 0 |
| | Illustrated pair | 512 | 126 | 422 | 422 | 419 | 419 | 1 / 4 |
| | Book region | 74 | 0 | 51 | 51 | 49 | 49 | 0 / 2 |
| Additional | Single | 674 | 664 | 664 | 664 | 664 | 664 | 0 / 0 |
| | Pair | 674 | 135 | 657 | 657 | 656 | 656 | 0 / 1 |
| | Compressed pair | 674 | 43 | 654 | 635 | 654 | 635 | 0 / 19 |
| | Variable widths | 372 | 4 | 319 | 319 | 319 | 319 | 0 / 0 |
| Unassigned | Single | 512 | 503 | 501 | 502 | 501 | 502 | 1 / 0 |
| | Pair | 512 | 169 | 511 | 511 | 511 | 511 | 0 / 0 |
| | Compressed pair | 512 | 14 | 504 | 482 | 504 | 482 | 0 / 22 |
| | Variable widths | 188 | 6 | 156 | 156 | 156 | 156 | 0 / 0 |
| New outlines | Single | 512 | 501 | 500 | 500 | 500 | 500 | 0 / 0 |
| | Pair | 512 | 164 | 512 | 512 | 512 | 512 | 0 / 0 |
| | Compressed pair | 512 | 22 | 507 | 482 | 507 | 482 | 0 / 25 |
| | Variable widths | 188 | 2 | 154 | 154 | 154 | 154 | 0 / 0 |

Square alone costs 25 compressed pairs on the new outlines, without retaining another single sign. The paired change under Mass is −4.88 percentage points (grouped 95% interval −6.84 to −3.13). Ink alone avoids the two ordinary page errors while preserving the 507 compressed pairs. This isolates a problem with estimating the number of signs from shape and confidence together. A square boundary can enclose a single compound sign or two separate drawings. No hard decision resolves that ambiguity here.

## Running the experiment

```sh
python -m radial.capture_mass image.png --research --eqg --output original-frames
```

The optional interface requires the local model weights. [Eighteen independent calls](interface.json), one for each row of the table, replayed four whole pictures and fourteen ordered sequences. A pixel-exact reconstruction does not imply correct grouping. The [released observations](freeze.json) include predictions for every intervention with verified reuse of unchanged earlier decisions. The [independent grade](result.json) reconstructs the concentration test by counting pixel pairs across components and checks both crops and recombination. The [kernel check](../../../../../../../../theory/ink_mass.json) covers the integer argument. The confidence values have no calibration guarantee.

Over the new 1,724 inputs the full Mass path took 10.20 s on one CPU core against 80.63 s for Page, including fallbacks. Medians were 2.30 and 47.48 ms respectively. The complete observation worker took 156.76 s with 3.51 GiB peak memory and zero swap. No weights were fitted. Source pictures, identifiers, crops and individual readings stay local.
