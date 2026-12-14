# Learning new hands on a fixed visual sensor

The same language model answered 27 of 192 English questions correctly with a reader given further print training, and 98 with a reader trained on handwriting and historical forms. The change was 37.0 percentage points (95% paired article interval 29.7 to 44.3). **The improvement did not extend reliably to Chinese answers.** The native model gained 4 of 152 answers (2.6 points, interval −1.3 to 6.6) on historical substitutions and lost five on the original mixed-print pages relative to the initial reader. The latter loss exceeded the two-point tolerance. The adaptation stays experimental.

## Where the improvement occurred

The [two training conditions](design.md) continued a common reader for 30,081 updates each. The camera, downstream language models, endpoint predictor and input images at assessment remained fixed. We screened [938,185 pictures](sources.json) against the held input images and both sensor views. The [adapted reader](hands-fit.json) saw 33,790,510 picture substitutions, including repeated appearances. Its fit took 399 seconds on one RTX 4090 D, with 2.49 GiB of peak allocated device memory. The [print comparison](print-fit.json) had the same schedule. These times exclude the preceding camera and language training.

| Evaluation | Original | Further print | Other hands |
|---|---:|---:|---:|
| English letters at 19,213 edited sites | 1,864 | 2,090 | 18,593 |
| Chinese forms at 4,531 edited sites | 235 | 231 | 1,935 |
| Native answers on the English changes, 192 | 35 | 27 | 98 |
| Native answers on the Chinese changes, 152 | 21 | 22 | 26 |
| Partner answers on the English changes, 192 | 76 | 77 | 120 |
| Partner answers on the Chinese changes, 152 | 33 | 34 | 34 |
| Isolated EMNIST ByClass, 116,323 | 5,904 | 6,200 | 68,283 |
| Isolated historical marks, 13,701 | 324 | 331 | 1,088 |

Site counts include both questions and their passages. Each article occurs twice, once for each question. Every reader could predict any of 34,840 labels on a single image. The adapted reader recovered 235/2,514 Hanziyuan pictures, 654/9,220 EvoBC and 199/1,967 OBIMD. All examples count, including 524 historical answers outside the alphabet. The claims concern these benchmark images. Unseen handwriting styles and wider use on photographs need separate evaluation.

The [answer results](result.json), [isolated assessments](individual.json) and [independent check](verification.json) separate the three questions of recognition, selection and exact reproduction. A [further experiment](encoder/design.md) trains directly on the strokes and asks how much of the visual encoder can be shared between symbols.
