# Correcting the reading direction of a line

Correcting two direction labels raised complete extraction of compressed sign pairs from **4 to 760 of 768**. A second check on each returned mark removed 15 accidental splits of ordinary pages at a cost of 11 correct lines among the 74 book regions. The earlier camera remains in service.

[Prospective comparison](protocol.md) · [Outputs](freeze.json) · [Paired results and decision](result.json) · [Ordinary command replay](interface.json)

## What changed

The [first fit](../) often chose the wrong reading direction. Two modes in the generator treated the index of a NumPy axis as the direction label. Concatenating on the first axis adds rows. The label associated with that operation said that the marks run from left to right.

We regenerated 262,144 training views (two per line) and matched all 2,415,919,104 image bytes and all boundary targets. Only the orientation labels changed for 22,902 training examples and 1,405 calibration examples. We used the same 234,318-parameter network, initialization and 8,192 updates. The [input record](inputs.json) includes two independent rectangular tests. A first attempt to start preparation requested 6 GiB. The inherited checker required at most 5 GiB and stopped it before any source was read. The bounded retry used one CPU with no swap.

The [refit](fit.json) took 49.96 seconds inside the training process on one RTX 4090 D with 2.52 GiB peak allocation. The board counter advanced 10.30 kJ between two samples 48.63 seconds apart, including any other use of that board. The confidence cutoff, learned by the original calibration rule, was 0.96799.

A second check measures the number of foreground crossings at full resolution within **each** proposed rectangle. If any mark is empty, too large to frame or above the earlier limit of 19 crossings, the ordinary page reader handles the original image instead. The stricter comparison additionally requires independent single-mark acceptance for every piece. All three preserve prior whole-mark decisions.

## Recovery of the entire ordered line

Success required the right count and at least 98% of the target ink in the right position, with the [registered limit on neighbouring ink](../design.md). The column labelled Page uses the previous general reader. First fit has the faulty labels. Corrected changes only those labels. Checked adds the crossing veto. Stricter also requires single-mark decisions. Aspect uses the long direction and an aspect-derived count with equal cuts.

| Panel | Input | Cases | Page | First fit | Corrected | Checked | Stricter | Aspect |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Original | Unequal lines | 564 | 6 | 456 | 450 | 449 | 384 | 94 |
| Original | Isolated signs | 768 | 758 | 758 | 757 | 757 | 757 | 0 |
| Original | Native pairs | 768 | 166 | 202 | 680 | 679 | 666 | 768 |
| Original | Earlier illustrated pairs | 512 | 126 | 203 | 390 | 385 | 376 | 408 |
| Original | Book regions | 74 | 0 | 58 | 60 | 49 | 40 | 20 |
| Original | Compressed pairs | 768 | 61 | 4 | 760 | 759 | 638 | 384 |
| Additional | Unequal lines | 372 | 4 | — | 315 | 315 | 262 | 84 |
| Additional | Isolated signs | 674 | 664 | — | 664 | 664 | 664 | 0 |
| Additional | Native pairs | 674 | 135 | — | 614 | 613 | 597 | 674 |
| Additional | Compressed pairs | 674 | 43 | — | 659 | 658 | 545 | 337 |

The additional panel used 757 further Hanziyuan silhouettes, 163 OBIMD and 768 EVOBC. The first two sources had 11 and 605 fewer silhouettes than requested. No gap was filled from another collection. Horizontal and vertical views shared their component images. Unequal lines contained three to eight marks. These are additional shapes from development sources. They can share character identities or other earlier uses. Book regions had been selected in the earlier study and supplied to the model. Their scores measure cutting a line in a given region, not finding it in a full photograph.

Relative to Page, Checked gained 66.8 percentage points on ordinary pairs (95% paired interval 63.4 to 70.2), 90.9 on compressed pairs (88.8 to 92.8), and 78.5 on unequal lines (75.0 to 81.9). On additional shapes these differences were 70.9 (67.5 to 74.2), 91.2 (89.2 to 93.3) and 83.6 (79.8 to 87.1). We resampled whole families within sources, keeping both directions together. An aspect rule recovers every ordinary pair because those synthetic inputs have equal, square cells. For unequal lines, the cuts matter. Of 319 accepted additional runs, the learned boundaries gave 315 complete lines and equal cuts at the same count and orientation gave 107.

The unguarded correction treated two of 490 paragraphs, 13 of 956 book inputs and none of 312 page views as a line of signs. Checked made zero such decisions. It correctly oriented all 665 accepted native pairs and all 758 accepted compressed pairs on the original sample. It still mistook one isolated sign for a line, fell short of the required 90% on native pairs (679/768) and fell below 54 complete lines on the book sample (49/74). The added sample met its thresholds. Our plan required both sets to pass.

## Inspect an image

With both camera releases installed on the local workstation, choose a new output directory.

```bash
python -m radial.capture_marks photograph.png --research --eqg --output extracted
```

A single image enters the model. No boxes, orientation label, language tag or requested character count are supplied. The comparison requires explicit selection because the [adoption criteria](protocol.md) failed. The earlier camera takes over when the new rule declines a line.

Open `stream.html` to inspect the returned marks. The files include the optional reversible `stream.eqg` and a separate PNG for each position. Where the decision was a whole sign or a run, `reassembled.png` must reproduce the original oriented RGBA samples. General page layout may change the underlying pixels. The command records that distinction in `capture.json`.

Ten fresh processes reproduced the first available example of each route and line direction in each cohort and the first complete and incomplete scanned cases. The initial verifier confused a declined proposal (axis −1) with a camera without that branch (null). The corrected verifier checks both conventions and independently checks the actual page rotation, boxes, stream and pixels. All ten HTML and EQG files reproduced their expected visual fingerprints. Timing on the screening panels reuses the archived fallback time for unchanged inputs. Complete extractions and character identities are different outcomes.
