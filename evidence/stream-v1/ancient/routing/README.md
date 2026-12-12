# A regular grid can also be a contents page

A learned cell detector and a spacing test activated the column reader on **91 of 96** full historical scans. The earlier chart reader retained all 115 book plates. One of 482 ordinary pictures would still have gone to the wrong reader. The first automatic route therefore **remains disabled**. Explicit use on a requested page remains possible. None of these counts measures character recognition.

| Page type | Images | Column decisions | Earlier chart decisions |
|---|---:|---:|---:|
| AncientDoc pages | 96 | 91 | 0 |
| Illustrated form charts | 115 | 0 | 115 |
| Previous dictionary and typeset controls | 204 | 0 | 0 |
| Additional controls, including forms | 278 | 1 | 0 |

The development set gave 22 of 24 detections and zero of 278 false positives at the selected threshold of 0.55. The false positive in the subsequent panel is page 17 of Jin Zhengji's English roots dictionary. Lines in the printed contents align lecture numbers, headings and page references. Six apparent columns and 104 regular pairs among 159 proposals gave a score of 0.556. The page reads across the lines. Geometry local to an adjacent pair does not establish reading order.

The [decision rule](plan.md) predates [calibration](selection.json) and the [test observations](freeze.json). Replaying the chart detector on all 693 images confirmed [the failure after routing](priority.json). The test scans also occur in the reader study, and the negative panels were used in a previous comparison with a different detector. Full scans and per-image decisions remain private. [AncientDoc source](https://huggingface.co/datasets/ByteDance/AncientDoc) · [Earlier chart reader](../../book-plates/routing/README.md)

## A second grid

A [directional check](axis.md) compared the contrast of projected ink along the two axes. The 24 earlier development scans and the earlier error selected a maximum ratio of 1.10. It retained 22 detections and rejected the contents page. When replayed on the earlier comparison it retained 91 scans, all 115 chart decisions and zero column decisions on controls. These data informed the change.

On [48 separate scans](axis-scans.json) from 24 additional groups, 42 passed the unchanged column gate and all 42 remained after the direction test. On [288 additional dictionary pages](axis-sources.json), 96 per book, three passed the column gate. The direction test rejected two contents pages but admitted a multiple-choice answer key in the affix dictionary (PDF page 615). Thus the second automatic decision **also failed**. An answer key can exhibit real structure in both directions. [Decision file](axis-result.json) · [Computation](../../../../radial/stream_read_direction.py)
