# Reading the marks more accurately leaves most answer errors intact

[Question and decision rule](protocol.md) · [Training](training.md) · [Sealed predictions](freeze.json) · [Paired results](result.json) · [New pages](../visual-reading/protocol.md)

Changing the reader's first visual layer reduced errors in the recovered marks by 90.3% on 256 uncut pages. The same reader found two additional answers among 512 questions. A training comparison found no measurable advantage from predicting the hidden parts of the teacher's representation.

The English and Chinese material comes from four [previously measured collections](../answer-prediction/transfer/protocol.md). Each page carries two different questions. These results describe development data. The model takes a complete rendered page and a question in glyphs. It produces a visible interval, its original image and an optional spelling. The original page stays intact when the question is blanked.

## Answers and spelling

Each collection has 128 questions. Exact requires the complete continuous answer in the correct physical location without extra visible ink. Spelled also requires the printed answer to pass the spelling test. Both counts pages with two correct physical answers. Blank counts exact answers after removing the visual question.

| Line reader | English news | English reviews | Chinese news | Chinese reviews | Exact /512 | Spelled /512 | Both /256 | Blank /512 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 57 | 45 | 17 | 14 | 133 | 122 | 23 | 10 |
| Joint | 59 | 44 | 20 | 12 | 135 | 134 | 24 | 10 |
| Blocked | 62 | 45 | 21 | 14 | 142 | 141 | 28 | 11 |
| Rotated | 58 | 46 | 18 | 13 | 135 | 133 | 26 | 10 |

Joint uses an additional prediction loss at masked marks. Blocked cuts its gradient to the line encoder, while Rotated exchanges targets among different occurrences of the same mark. The prediction network is absent during inference. Original uses the previous camera with the same reader. All four use the same learned writer and spelling mechanism.

Joint gained eight answers and lost fifteen against Blocked. Its four-collection difference was −1.37 percentage points with a paired 95% interval of [−3.13, 0.39]. It gained and lost eleven against Rotated [−1.76, 1.76]. Against Original the 14 gains and 12 losses gave +0.39 points [−1.56, 2.34]. Intervals resample documents within collections 10,000 times. None supports the predicted advantage. The second sample compares the preselected Joint camera with Original. Blocked remains a control.

## Where the errors enter

| Line reader | Visible edits | One-to-one boxes | Correct boxes and marks | Reachable answers | Missed despite reachability |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 2077 | 88180 | 86157 | 511 | 378 |
| Joint | 201 | 86401 | 86263 | 511 | 376 |
| Blocked | 184 | 86428 | 86311 | 512 | 370 |
| Rotated | 164 | 87053 | 86937 | 511 | 376 |

Edits count insertions, deletions and substitutions in the stream of 88,517 visible glyphs. Matching boxes require one centre per crop and one covering crop per centre. A shifted boundary can preserve the correct sequence while losing a geometric match. Reachability means that a permissible interval could return the complete answer. It leaves open whether errors elsewhere on the page changed the reader's decision. Joint missed 376 reachable answers. This motivates training on differences between questions about the same page.

The full Joint configuration contains 21,156,826 learned parameters, including the 671,813 in the camera. The original configuration uses 20,732,233. These numbers exclude nonlearned data and do not measure execution time. The [independent workload](../visual-reading/protocol.md) includes image decoding, recognition, selection and spelling.
