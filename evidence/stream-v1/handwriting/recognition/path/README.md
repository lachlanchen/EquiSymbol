# A smaller character table with a reversible drawing

The reader keeps the pixels even if it mistranscribes a character.
Its class table occupies **1,247,040 bytes** for 24,956 labels, a
10.25-fold reduction from 12,777,472 FP32 bytes. Each character has
48 one-byte addresses into six dictionaries of 256 sixteen-dimensional
vectors. The vectors cost 49,152 bytes in total. Reusing dictionaries
for alternate blocks in each of three stages shares parameters across
characters and coordinates. The equidistant output codes themselves
do not account for the saving.

## Which state to deploy

The [three-stage fit](../shared/fit.json) scored well on the
[repeated handwriting test](../shared/result.json) but failed its
[separate calibration](../shared/option.json). Its 1,507 correct
handwritten readings trailed the dense continuation at 1,551 out of
2,292. A [crossed comparison](../separation/) implicated changes in
the visual features as well as the table. We [fixed the selection
rule](plan.md) before running ten candidate states. The [winner](selection.json)
takes the midpoint between conversion and the end of training on
the three-stage path. Every address is identical between its two
endpoints. The midpoint got 1,535/2,292 handwritten, 6,491/6,763
calligraphic and 10,128/13,707 historical readings right on calibration.
Only one state runs at inference.

The following clean subsets come from the [same 76,252 recordings](freeze.json)
as the [previous comparison](../). These data have already been studied.
The table gives first choices before rejection. Intervals describe
differences in percentage points from the indicated control, resampling
writers and characters separately with 10,000 paired draws. The historical
collection has no writer resampling. STUST has six writer IDs.

| Collection | Dense | Faces | Final three-stage | Midpoint | Midpoint − Faces, writer / character | Midpoint − dense, writer / character |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| STUST, 55,514 | 31,442 | 31,971 | 36,963 | 33,792 | +3.28 [2.52, 4.17] / [3.05, 3.53] | +4.23 [3.26, 5.36] / [3.98, 4.51] |
| Bei, 3,235 | 1,388 | 1,392 | 1,360 | 1,382 | −0.31 [−0.90, 0.25] / [−0.85, 0.22] | −0.19 [−0.77, 0.37] / [−0.81, 0.43] |
| Tie, 3,779 | 1,907 | 1,911 | 1,860 | 1,899 | −0.32 [−0.85, 0.24] / [−0.87, 0.24] | −0.21 [−0.87, 0.45] / [−0.84, 0.42] |
| Historical, 13,701 | 9,915 | 9,954 | 9,964 | 9,976 | +0.16 / [−0.14, 0.46] | +0.45 / [0.12, 0.77] |

[All nine checks passed](result.json) under the 1.5-point engineering
margin. The earlier two-stage refit recognized 38,283 STUST recordings.
It missed a separate calibration requirement. A single choice across
collections has a cost. Even the midpoint made 21,722 first-choice
errors on STUST. At its 0.68 cutoff it accepted 16,856 of those 55,514
recordings, including 16,353 correct. Precision among accepted readings
fell to 57.7% on Bei and 72.2% on Tie. Retain the image when in doubt.

## Package and time

The [compact reader](camera.json) has 1,621,806 continuous parameters
and 1,197,888 discrete indices. The dense Faces model has 4,803,886
continuous parameters. The weights with labels and manifest occupy
7,941,478 versus 19,472,023 bytes, **2.45× smaller**. Relative to a
hypothetical one-byte-per-coordinate dense table, omitting the costs
of scales and calibration, the name table alone would be 2.56× smaller.

The [int8 assistant](../../../assistant/package.json) uses 80,799,224
language bytes or 116,907,720 bytes with its usual optical assets.
Adding the optional reader gives 124,849,198 bytes with the midpoint
or 136,379,743 bytes with Faces. The corresponding FP32 totals are
362,288,694 and 373,819,239 bytes. This addition leaves the language
model unchanged. Book storage, specialist models, pretrained partners,
code, libraries and working memory are separate.

A [one-core test](deployment.json) used the first 16 recordings from
each set and five alternating passes. Ordinary reads took 19.91 ms
per image at the midpoint and 16.91 ms with Faces. A compiled
addition and Walsh transform reduced these medians to 15.55 and
15.05 ms. The 64 first choices, top-five lists and acceptance decisions
all matched the GPU for each reader. Both CPU paths returned identical
fields and encoded packets for a given reader. Cold CLI wall times
with the standard kernel were 1.51 and 1.86 s. Peak RSS, including
Python and Torch, reached 646 and 665 MiB. Startup and compiler costs
vary. The first benchmark attempt lacked the local archive dependency
and stopped before the first call.

## Try an image

Use the [single-glyph interface](../../../../../radial/stream_portable_ink.py)
with the verified assets from this research installation. The two
files are a lossless image and the editable activation. A JSON record
keeps the optional text and its confidence separate.

```bash
profile=.local/stream-v1/handwriting/recognition/path/camera/reader.json
sha=2304d140673781937e708c10c8320092fc4768db03abb3fcb01ef4e1ce842f36
python -m radial.stream_portable_ink glyph.png --camera "$profile" "$sha" --out-dir reading
python -m radial.stream_portable_ink reading/layer.eqv --out-dir pixels
```

Recovering the image from an activation needs no trained weights.
To project the stored features, also pass the original camera and
`--inspect`. Add `--edit 水` for an explicit alternative, then
`--undo` on the edited packet to reverse it. These interventions
change only the proposed reading. The compressed weights and the
individual data remain local under the [source terms](../stust/sources.md).

The Chinese handwriting data set is provided by Dept. EECS, Southern Taiwan University of Science and Technology. We wish to express our gratitude for their contribution.
本論文所使用之中文手寫字集，由南臺科技大學電子系所提供，謹此一併感謝。
Use is limited to noncommercial research under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
