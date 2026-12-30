# A visual reader in one offline file

The offline edition of Lines met all four delivery criteria. It returned **544 exact answers from 768 pictured requests**, with 519 also at the right location. The GPU version gave 543 and 518. The word F1 difference was 0.05 points (95% interval −0.16 to 0.32). The same questions were used twice, so this comparison assesses whether the model still works when it leaves the workstation software stack.

The browser opens a single 69.79 MiB HTML file from disk. Its line camera and its answer network run locally through WebAssembly. Each request can contain two pictures, typed English, or saved EQG streams. A picture can contain a mark with no spelling. Inspect the source marks beside the proposed answer. Save either layer to keep the pixels. Reading a file with different marks is a new prediction.

[Desktop view](wide-printed.png) · [Narrow view](phone-printed.png)

The two screens show authored checks. They asked where a library moved and when a clock was repaired. In each case the ordinary model read the two images and the browser highlighted its answer. We also tested typing, mixed input and reading back saved packets, including packets without character names. Two invalid files were rejected. Neither check contributes to the scores below.

## Same questions, different runtime

We gave both readers the same 768 pairs of PNGs from the [GPU study](../screen-energy/). They show 192 [SQuADShifts](https://proceedings.mlr.press/v119/miller20a.html) passages with two questions each, each printed in two layouts. A new question sees no previous answer. The GPU conditions were known before this comparison. Replaying them tests whether the model travels to a browser.

| Source | Runtime | Attempts | Exact | Word F1 | Located | Both layouts | Both questions |
|---|---|---:|---:|---:|---:|---:|---:|
| Pooled | GPU | 768 | 543 | 81.71 | 518 | 265 | 195 |
| Pooled | Browser | 768 | 544 | 81.76 | 519 | 266 | 196 |
| Wikipedia | GPU | 384 | 278 | 83.17 | 268 | 136 | 105 |
| Wikipedia | Browser | 384 | 279 | 83.28 | 269 | 137 | 106 |
| Reddit | GPU | 384 | 265 | 80.24 | 250 | 129 | 90 |
| Reddit | Browser | 384 | 265 | 80.24 | 250 | 129 | 90 |

Located requires an exact answer and at least 80% precision and recall against the same reference's character centres. The two-layout count includes questions answered exactly in both presentations. The two-question count includes page layouts on which the model answered both questions exactly. Each of these columns has half the attempts in the row as its denominator.

| Browser minus GPU, points | Mean | Low | High | Gains | Losses |
|---|---:|---:|---:|---:|---:|
| exact | 0.13 | 0.00 | 0.39 | 1 | 0 |
| f1 | 0.05 | -0.16 | 0.32 | 1 | 1 |
| physical | 0.13 | 0.00 | 0.39 | 1 | 0 |

The 95% intervals use 10,000 paired draws of whole paragraphs. Gains and losses count individual requests, with a fractional F1 change in either direction counting once. The browser gave 760 answers with readable spelling. Across all 768 attempts, 758 had the same nonempty spelling in both runtimes. The counts with byte-identical answer and source packets were 758 and 0. The location lists agreed on 742 nonempty quotations. A spelling can survive a change of location.

## From a file to a visible answer

With networking disabled, Chromium took 2.04 seconds from the start of the browser procedure to readiness. From sending both PNGs through the ordinary file controls to the visible answer, the median was 1.427 seconds and the 90th percentile was 2.422 seconds. Starting at submission gave a median of 1.335 seconds. The serial replay took 1413.40 seconds including the test harness and exports. This one-core run measures a different execution environment and includes different work from the GPU timing. Narrow layouts were tested on this workstation.

One request exceeded the line reader's symbol limit. Seven replies contained a mark without a spelling. All eight cost a full miss. Of the remaining responses, 21 came from the short answer bank. Browser peak memory for the replay group was 650.55 MiB, with process swap disabled. The browser stores dense weights in half precision and computes with single-precision values. A change of runtime can affect rounding.

## Can a different file carry the same print?

The zero count for source file agreement prompted a [separate comparison](packets.json). Both implementations chose quotations in 746 requests. Of those they returned identical lists of rectangles in 742. We compared every dimension and every RGBA byte of all 12,492 marks at these locations. All were identical. The browser uses its own deflate stream for new drawings. Repackaging the browser packet with the workstation's encoder gave the identical original file for all 742. Four quotations had different locations and different source pixels. An equality test on compressed file bytes alone would miss the distinction. The [check](../../../research/compare_print_packets.py) leaves the primary counts unchanged.

The [exporter](../../../equisymbol/portable_lines/export.py) reads verified weights. This repository ships the code and aggregate records. File SHA-256 is `b13e9d77bfecba68ea7286a44458000319fba61538f3e1528d5afb427fc951ef`. The [commands](../../../docs/reading.md) require the installed edition.

[Plan](protocol.md) · [Package and interface](release.json) · [Browser](browser.json) · [Scores](result.json) · [Source](../../../research/portable_lines/)
