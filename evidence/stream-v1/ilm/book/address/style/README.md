# When the question changes typeface

The same learned reader that found a heading and its date 291 times in 292 test questions fell to 93 when a new typeface carried the question. A small map learned from isolated letters recovered **291 of 292** on that typeface. Two further faces gave 163 and 167 hits. The difference matters in practice. The reader sees measurements of the printed question even when a caller types it.

[Protocol](protocol.md) · [Original page comparison](../) · [Measured results](result.json) · [Independent recount](recount.json) · [Reading a set of marks together](set/)

## Aligning pictures

We took the 26 different lowercase Latin letters in the training keys, with their ordinary impressions as anchors. The training observations were 4,160 renderings in 20 faces at eight sizes. Each carried the same thin visual description used for the held questions. No word identities, reader losses or date locations entered this fit. Letter identity supplied the pairing across fonts. Inference uses a closed bank of unnamed pictures. This remains a 26-way visual classification problem, even without outputting character names.

A constrained ridge map projects 258 numbers into the 25-dimensional regular simplex. With input matrix $X$, target vertices $Y$, ordinary anchors $T$ and vertex matrix $V$, it minimizes

$$
\|XW-Y\|_F^2+\|W\|_F^2\quad\text{subject to}\quad TW=V.
$$

The equality refers to the real-valued solution. All 26 winning classes were preserved after columnwise int8 rounding. Stored size is 13,476 bytes, including 6,450 fitted coefficients, 25 scales, 26 anchor measurements and the header. Add these to the 130,530 reader parameters and the 34,276 learned page filter values when counting the full path. The map supplies the winning picture's measurement to the key encoder. Original line positions, the underlying page and the reply pixels are retained. This step adds computation and storage to the prior reader.

## Complete pairs on the 65 original pages

The three numbers give joint heading-and-date hits with the original visual measurement, closest ordinary picture and fitted alignment. The page, scoring rule and question order are fixed. The earlier ordinary and serif outcomes were known before designing this experiment. The two italic and monospaced files were additional, untrained styles on the same repeated questions. Results concern a single dictionary layout.

| Reader and question style | Development, 281 | Test, 292 |
|---|---:|---:|
| Fixed, ordinary | 280 / 280 / 280 | 291 / 291 / 291 |
| Fixed, DejaVu Serif | 91 / 122 / 280 | 93 / 122 / 291 |
| Fixed, Lato Italic | 44 / 110 / 149 | 59 / 132 / 163 |
| Fixed, Ubuntu Mono | 118 / 144 / 144 | 120 / 167 / 167 |
| Predict, ordinary | 280 / 280 / 280 | 289 / 289 / 289 |
| Predict, DejaVu Serif | 43 / 120 / 280 | 36 / 118 / 289 |
| Predict, Lato Italic | 94 / 141 / 168 | 119 / 158 / 184 |
| Predict, Ubuntu Mono | 45 / 173 / 173 | 49 / 191 / 191 |

Both aligned readers declined both fields for every absent key in every group. A joint hit requires overlap of both regions with their corresponding originals, allowing some boundary error. The stricter coverage check for aligned Fixed on test counted 262, 262, 152 and 154 complete pairs in table order. A returned date image still requires interpretation.

The comparison averaged the three changed faces within each page and resampled those pages together 10,000 times. For Fixed, the mean joint gains in percentage points over unchanged measurements were 38.98 [33.37, 44.55] on development and 39.85 [35.40, 44.30] on test. Over the nearest picture they were 23.47 [19.75, 27.21] and 23.40 [20.00, 26.82]. Both readers passed the [predeclared checks](protocol.md). Ubuntu Mono gave no benefit over nearest matching.

## Cost and reproduction

The [CPU fit](fit.json) took 1.92 s. A separate direct linear solve reproduced the coefficients to 2.74 × 10⁻¹³. Rounding changed three decisions on the training renderings and zero in the [question bank](preparation.json). The [batch run](freeze.json) took 629.64 s on one CPU. Of 27,504 requests, 16,788 needed a new forward pass. Reuse required identical weights, page, lengths, positions and measured pixels of the entire batch. The [audit](verification.json) reproduced all selected classes and both probabilities in their original precision. Fourteen of 33,576 new distributions differed by more than 0.0001 in the largest probability compared with double precision, by at most 0.000233. The probability should not be interpreted as calibrated confidence.

The [recount](recount.json) checked 192,528 measurements, 73,344 address changes and all 840 interval summaries. An initial check paired two lists in different orders. The corrected replay keys by the original page and condition. No selected address or grade was changed. Public records give counts, identifiers and digests. Scans, letter keys for the book entries and individual replies remain local.
