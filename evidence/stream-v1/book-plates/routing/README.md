# Routing a scan without a user crop

A 962-coefficient classifier checks four orientations of an ink preview and passes the winning view to the unchanged [book detector](../README.md). It activates the display path only when there are at least two marks. The prior detector activated on 48 ordinary pictures. The combined path passed the original and [new criteria](study.md).

| Uncut inputs | Images | Detector alone active | Classifier triggered | Final active |
|---|---:|---:|---:|---:|
| Previous historical books | 48 | 48 | 48 | 48 |
| Previous ordinary controls | 204 | 48 | 0 | 0 |
| Additional historical pages | 67 | 67 | 67 | 67 |
| Additional ordinary controls | 278 | 36 | 2 | 0 |

The two intermediate false triggers were an English root dictionary page and a FUNSD form. Neither produced a display mark. Negative controls include correlated variants. Zero final activations on this sample cannot guarantee the same behavior on an arbitrary image.

## Did the reader keep the ink?

The additional 67 scans cover all remaining test page numbers of the four books in the [original ranges](../source-plan.md). Of these, 56 appeared in an earlier **text** recognition study. All 67 were outside the fitting and calibration pages of both components. All 67 have the correct orientation. After an additional 90°, 180° or 270° rotation, cycled in roster order, all 67 returned the same upright image and detections.

| Additional historical pages | Matched | Returned | Reference |
|---|---:|---:|---:|
| 汉字演变五百例 | 119 | 120 | 121 |
| 汉字演变五百例及续编, supplement | 91 | 92 | 92 |
| 细说汉字 | 135 | 136 | 136 |
| 汉字字源 | 325 | 326 | 325 |
| Total | **670** | **674** | **674** |

The match F1 was .9941 at intersection over union .5. The output contained 982,345 of 984,862 marked dark pixels. Sixty-one pages had a one-to-one match with no extras. Every returned rectangle passed a lossless RGBA round trip through a framed visual stream, including the four unmatched predictions. The [original 48-page counts](../result.json) stayed unchanged. The private references are visual model annotations, with seven uncertain boundaries among the additional marks. None were dropped.

## The subject of the column

There were 31 new subject pages across the two column books. None of the printed names or their accepted variants repeated a name from the previous 107-page study. Two pages had an extra mark outside the column and were withheld by the geometry check. Those empty answers are failures. The full reader returned 29 correct suggestions, including 27 that used the primary spelling. All 29 came from unlabelled crops. The full page heading, explanatory text and dictionary keys were unavailable to the name classifier.

| Identified subject | New pages /31 |
|---|---:|
| All detected forms in the column | 29 |
| Final form alone | 11 |
| Last three | 27 |
| Earlier forms with the final three removed | 21 |
| Mean sign score | 25 |
| Mean single-character CTC probability | 28 |
| Equal-weight mean of both networks | 27 |
| Reversed column | 27 |
| Another page, same book | 0 |

The full column improved 18 answers over the last form, with no losses. The conservative paired 95% interval was +23.5 to +77.4 percentage points. This replicates a benefit from multiple drawings on these pages. The final three had scored 24/24 in the earlier test. Here the difference between all forms and three was two gains without loss, interval −12.6 to +23.7 points. The comparison with mean CTC also remained unresolved, one gain and no loss. One cannot attribute the gain to a particular form of fusion. The classifier can recognize a subject even when it cannot accurately date or transcribe individual marks.

## Resources and evidence

The [classifier fit](fit.json) took 11.36 s on one core. The selected fit reached its 140-iteration limit, with gradient norm 2.13 × 10⁻⁶. The compact page gate occupies 8,222 bytes. It chose .95 as the threshold on 32 positive and 246 negative development pages. It adds a median of about 1.9 ms for the entire routing check on the new controls. The median through detection and cropping was 107 ms on the 67 additional historical pages. Computing optional optical names added 12.04 s in total over that group. These measurements exclude language generation. The production path keeps the original stream on a rejected name.

The [page inventory](sources.json), [review inventory](references.json), [feature design](features.md), [locked predictions](freeze.json), and [full assessment](result.json) cover the comparison. The page sensor, scans, and individually addressed outputs remain local. The [verification script](../../../../research/grade_stream_routing.py) checks every emitted image against the originals before the reference join.
