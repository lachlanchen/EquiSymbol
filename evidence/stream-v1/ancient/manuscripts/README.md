# Keeping the writing before trying to read it

On 112 Hán-Nôm pages the camera returned 21,912 of 22,032 annotated locations in order. This included **4,808 of 4,822 supplementary characters**. The optical reader assigned the right reading to **none** of these supplementary forms. Saving the ordered images lets another part of the model use a form whose transcription failed.

Each [camera output](../../../../radial/stream_manuscript.py) has an ordered rectangle, source location, column and the exact pixels in that rectangle. A separate optical pass can propose a label on a copy. Neither a Unicode lookup nor agreement with a proposed label is a condition for retaining the drawing. All 36,362 automatically selected pictures in the adapted condition across both collections survived both native and partner transport exactly. This is a test of the two intermediate formats. No language model generated transcriptions in this comparison.

## What training changed

The same 106,917-parameter network starts from the published column reader. Only the detector receives new weights. It trains on 25,082 locations from 197 full pages in eight groups, with synthetic views in one quarter of each batch. Calibration uses 25 pages from two other groups. The remaining four groups serve as the Hán-Nôm test. No AncientDoc page entered the fit.

| Detector and scale settings | Ordered F1 on Hán-Nôm | Hán-Nôm character error | AncientDoc character error |
| --- | ---: | ---: | ---: |
| Published | 94.40% | 57.51% | 49.13% |
| Published with its own calibration | 97.75% | 53.31% | 48.72% |
| Published with the new settings | 97.29% | 55.57% | 52.09% |
| Adapted with the old settings | 98.89% | 54.88% | 43.21% |
| Adapted with its own calibration | 99.05% | 52.22% | 41.20% |

Each work group receives equal weight. A location needs intersection over union of at least one half. We maximize the number of one-to-one matches that respect both reading orders. Dropping the order constraint added six matches to 21,912. The [Lean argument](../../../../research/formal/StreamPageOrder.lean) bounds all increasing assignments by a cover of incompatible pairs. Requiring the right reading as well restricts the feasible set. The [measurement code](../../../../research/stream_manuscript_order.py) builds the matches directly from page coordinates.

The adapted detector improved ordered F1 in all four groups. The mean improvement was 4.65 percentage points over the published detector and 1.29 over the calibrated one. The [plan](plan.md) required at least two points against **both**. This misses the criterion for an optional manuscript reader. Keep the existing deployment. The corresponding interval against calibration (0.73 to 1.70 points) resamples just four groups. It describes these works.

On the separate 48 reserved pages of 24 AncientDoc works, adaptation reduced character error by 7.92 points against the original (paired 95% interval 5.12 to 11.30). Twenty works improved and four regressed. The optical comparison uses the same 21,760 character bank throughout. Of the 22,033 normalized Hán-Nôm reference characters, 5,068 were outside this bank. There was no exact whole-page transcription in the adapted condition on either collection. [The follow-up](context/plan.md) asks whether the model can answer a question with the actual neighboring drawing, without transcribing the page.

## Evidence and attribution

* [Source plan and terms](material.md), [addresses](sources.json), [inventory](inventory.json), [reservation](reservation.json), [input checks](inputs.json) and [training views](views.json). Individual pages, text and reading records remain local.
* [Training](detector.json) took 65.4 seconds for 6,144 updates on one RTX 4090 D. [Calibration](choice.json) selected update 3,072, scale 1,024, threshold 0.60 and expansion 0.92. [Emission](freeze.json) used FP32 GPU descriptors and CPU scoring. The median time for the adapted detector to locate a page was 350 ms. Transfer and optical reading added separate median costs of 137 and 126 ms.
* [All results](result.json) and [independent replay](verification-geometry.json) cover 800 outputs, 183,810 crops and 560 positional alignments. A second implementation recovered all 20 intervals to within 3 × 10⁻¹⁷.
* The [Hán-Nôm OCR corpus](https://huggingface.co/datasets/Aerbote88/nom-ocr-data/blob/e1a8556de738a7d3262152429594b036fc854996/README.md) was annotated by Albert Errickson, with annotations under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The source credits the National Library of Vietnam, Thắng Nghiêm Temple in Hà Nội and Phổ Nhân Temple in Hưng Yên, digitization by the Vietnamese Nôm Preservation Foundation and digital stewardship by Columbia University Libraries. The detector also builds on earlier column data described in the [original study](../README.md). The transfer test uses [AncientDoc](https://aclanthology.org/2026.findings-acl.1438/) and the previously reserved work order.
