# Recovering plates of historical glyphs from a book scan

An opening in a dictionary may show several handwritten or ancient forms alongside modern prose. A transcription can drop those forms entirely. This reader predicts their locations and returns the pixels in reading order. The figures below are for the first reader, evaluated before any page classifier.

| Original pages, 12 per source | Matched / reference | Outputs | Intersection-over-union F1 at .5 |
|---|---:|---:|---:|
| 汉字演变五百例, second edition | 87/87 | 87 | 1.000 |
| 汉字演变五百例及续编, supplement | 76/78 | 77 | .981 |
| 细说汉字 | 90/90 | 90 | 1.000 |
| 汉字字源 | 238/238 | 238 | 1.000 |
| Total | **491/493** | **492** | **.997** |

On 45 of 48 pages every item had a match and there were no extras. The reader retained 778,534 of 780,727 dark pixels in the reference marks, including losses from missed boxes. It captured all marked ink for 483 of 493 references. Contact with rules can affect that count. These are model-reviewed boxes in familiar layouts. Three of the 48 pages also appeared in an earlier optical evaluation. See the [page roster](sources.json), [reference inventory](annotations.json) and the [selection rules](source-plan.md).

Ordinary text segmentation produced 23,869 crops and matched 181 marks. It is designed to recover the surrounding prose as well. Replacing the predicted boxes with boxes from another page of the same book gave 111 matches. Paired, book-stratified bootstrap intervals for the gain in F1 were [.9783, .9855] over text segmentation and [.7284, .8165] over another page. A geometric match does not establish a correct reading.

**This first layer fails the [automatic routing criterion](training.md).** It activated on 48 of 180 ordinary typeset test images, far above the combined ceiling of two in 204. It stayed off on the 24 English book pages. Negative pages produced 446 marks. All 938 returned rectangles across both panels, including false positives, survived the visual frame round trip with exact dimensions and RGBA pixels. Reversing their order and repeating an address through the local symbol code also recovered the requested sequence. These checks concern cropped pixels. They cannot restore a stroke omitted at detection.

The [fit](fit.json) used 142,285 parameters, 579,092 bytes of stored state and 457.6 seconds on one CPU core. The selected detector had a median 103 ms per target page through cropping. The 48 target pages took 4.82 s, versus 119.38 s for the full camera and its additional reading work. The [output seal](freeze.json) binds the original private images, predictions and framed replies. The [score record](result.json) includes every decision. The scripts for [training](../../../research/train_stream_plates.py), [emission](../../../research/emit_stream_plates.py) and [verification](../../../research/grade_stream_plates.py) require the original local books and annotations.
