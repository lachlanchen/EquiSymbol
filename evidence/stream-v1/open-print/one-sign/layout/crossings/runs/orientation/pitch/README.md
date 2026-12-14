# A stronger cut for regular lines

When two written shapes have about the same width and height, the relative lengths of the two sides of their photograph give a useful clue. That clue can also be misleading. Two compressed drawings can fit on a square, and a rectangular page can look like a line.

We reused the [corrected network](../) and all its seam positions. The [decision rule](protocol.md) changes the confidence needed to split, depending on whether the proposed regions resemble individual squares. It also checks detail on a common grid in addition to the original pixels. These changes require **zero new learned weights**. The emitted glyphs retain their original resolution.

## Complete lines

A success requires the entire ordered line, including the right number of glyphs and at least 98% of the intended ink in each position, under the original limit on neighbouring ink. Page is the incumbent. Checked accepts only regions passing the full-resolution crossing test. Margin changes confidence alone. Resolution changes the crossing check alone. Pitch combines them.

| Source | Layout | Cases | Page | Checked | Margin | Resolution | Pitch |
|---|---|---:|---:|---:|---:|---:|---:|
| Original | Single | 768 | 758 | 757 | 758 | 757 | 758 |
| | Pair | 768 | 166 | 679 | 736 | 680 | 737 |
| | Compressed pair | 768 | 61 | 759 | 754 | 759 | 754 |
| | Variable widths | 564 | 6 | 449 | 458 | 449 | 458 |
| | Illustrated pair | 512 | 126 | 385 | 416 | 389 | 422 |
| | Book region | 74 | 0 | 49 | 49 | 51 | 51 |
| Additional | Single | 674 | 664 | 664 | 664 | 664 | 664 |
| | Pair | 674 | 135 | 613 | 656 | 614 | 657 |
| | Compressed pair | 674 | 43 | 658 | 654 | 658 | 654 |
| | Variable widths | 372 | 4 | 315 | 319 | 315 | 319 |
| Unassigned | Single | 512 | 503 | 500 | 501 | 500 | 501 |
| | Pair | 512 | 169 | 506 | 511 | 506 | 511 |
| | Compressed pair | 512 | 14 | 506 | 504 | 506 | 504 |
| | Variable widths | 188 | 6 | 152 | 156 | 152 | 156 |

On regular pairs Pitch gained 58, 44 and 5 complete answers over Checked with no losses. The grouped 95% intervals for the changes were +5.73 to +9.51, +4.75 to +8.46 and +0.20 to +1.95 percentage points. On compressed pairs it lost 5, 4 and 2 complete answers with no gains. The higher threshold on square images creates a specific cost.

The first two panels informed this design. The third uses 1,024 [unassigned HUST-OBC marks](../../../../../../../heritage/oracle/sources.md) previously used for visual comparison. Their meanings are unknown. These are synthesized layouts. The experiment measures separation of ink, with no credit for recognition or historical interpretation.

## Why it stays optional

Both single modifications preserved all ordinary page decisions. Combining them led to two new line decisions among 312 page views, with none on 490 paragraphs or 956 book entries. The book-region requirement was 54 of 74, and the independent single-sign requirement was at least 503 of 512. Pitch reached 51 and 501. The [qualification](result.json) therefore failed. The image route retains its existing default.

| One CPU, complete invocations | Page total | Pitch total | Page median | Pitch median |
|---|---:|---:|---:|---:|
| Original | 427.50 s | 71.22 s | 107.23 ms | 4.96 ms |
| Additional | 220.28 s | 26.53 s | 61.59 ms | 3.40 ms |
| Unassigned | 165.65 s | 18.70 s | 71.88 ms | 4.32 ms |

Order alternated. Slow fallbacks are included. The [frozen observations](freeze.json) took 1,097.16 seconds including controls and evidence preparation. A preliminary attempt stopped on a verifier mismatch in how two archives represented a missing axis on ordinary pages. The [correction](https://github.com/lachlanchen/EquiSymbol/commit/bcc1ceb) accepts those two empty sentinels for comparison and leaves the recorded fields intact. No grade was consulted.

## Use with local weights

```bash
python -m radial.capture_line page.png --research --eqg --output new-line
```

Inspect the capture manifest, original frames and reversible EQG stream together. A reconstructed image can preserve every pixel while still representing the wrong grouping. The [input ledger](inputs.json) and [CLI replay](interface.json) on 14 original inputs bind the comparison to its actual inputs and software. Per-image records and restricted images stay local.
