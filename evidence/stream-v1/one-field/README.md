# One reader for two kinds of image

The shared reader returned **2,077 exact answers on 5,349 DocVQA questions about 1,286 pages**, up from 2,006 with the earlier scan specialist. Among the 1,897 questions with neither a training source ID nor a matching training image, the gain was 59 exact answers. Predicting a hidden word at its location during earlier training did not show an advantage over the other two training objectives.

[Protocol](protocol.md) · [Parameter inventory](release.json) · [Response commitment](freeze.json) · [Complete results](result.json) · [Independent scan recount](../two-fields/)

## What entered the model

A regular paragraph can be read one line at a time. On a report that approach can conflate a row heading, a second column and a footnote. One learned selector saw a 96 × 96 reduction of the whole input. It sent each image to the line camera or the scan camera. The routes shared the representation of marks and one visual language model. Typed text and supplied marks entered at the same intermediate layer without an image classifier. An answer includes a picture of the selection and a proposed reading. Some pictures have no name.

The evaluated Aligned model has 21,265,143 parameters including both cameras, the selector, the writer and the corrections. 185,602 adjust the reader on the document path. The packaged files take 99,852,906 bytes. The comparison model, Qwen3-VL-2B-Instruct, has 2,127,532,032 parameters. The size ratio is 100.05. A size ratio by itself says nothing about the accuracy or speed of an answer.

## What a missing word can teach

Three [previously trained readers](../context-words/) received the same adaptation. Their language weights stayed fixed. Direct had learned from intact requests. The other two also tried to predict a representation computed with the hidden words visible. Aligned targeted the same position. Next shifted the target to a different hidden word. This tests the specific transfer prediction suggested by [I-JEPA](https://arxiv.org/abs/2301.08243). An external language teacher provided the training targets. It takes no part in the deployed calculation.

| Model | Exact / 5,349 | ANLS | Disjoint exact / 1,897 | Disjoint ANLS |
| --- | ---: | ---: | ---: | ---: |
| Direct | 2054 | 51.09 | 758 | 54.55 |
| Next | 2058 | 50.85 | 774 | 53.64 |
| Aligned | 2077 | 51.13 | 767 | 54.19 |
| Erased question | 138 | 3.86 | 48 | 3.90 |
| Different document | 17 | 0.77 | 9 | 1.03 |
| Scan specialist | 2006 | 48.69 | 708 | 49.62 |

Each adaptation used 54,194 updates and 440,472 training views from 37,120 questions. Direct took 730.2 s, Next 730.3 s and Aligned 734.3 s in separate runs. After training, a [continuity test](continuity.json) checked the four common input formats and reversal of an edited glyph on two examples per model. The [open-page study](../field-sessions/) tests reusing a question on the larger sample.

The two interventions kept Aligned fixed. The specialist comes from the [earlier scan experiment](../document-reading/), which defines ANLS on a 100-point scale and the source disjointness test. We tried every question from the single-page DocVQA validation files. The thumbnail selected the scan path for 1279 of 1285 distinct scans.

| Aligned minus | All, ANLS points [95% interval] | Disjoint |
| --- | ---: | ---: |
| Direct | 0.04 [-0.95, 1.06] | -0.36 [-1.95, 1.24] |
| Next | 0.29 [-0.74, 1.36] | 0.55 [-1.07, 2.17] |
| Erased question | 47.27 [45.36, 49.20] | 50.29 [47.37, 53.18] |
| Different document | 50.36 [48.44, 52.28] | 53.16 [50.23, 56.07] |
| Scan specialist | 2.44 [1.32, 3.54] | 4.57 [2.83, 6.35] |

Choosing the other document left only 17 exact answers and removing the question left 138. On disjoint scans Aligned gained 4.57 ANLS points over Spatial [2.83, 6.35]. Its changes from Direct and Next were −0.36 [−1.95, 1.24] and +0.55 [−1.07, 2.17]. The comparison to Spatial includes differences beyond the training objective. Only the comparisons with Direct and Next address the transfer question.

## Does the original line reader survive?

| Print | Model | Questions | Located | Spelled | Both | Both located on one page |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Sans | Direct | 770 | 360 | 329 | 329 | 89 |
| Sans | Next | 770 | 363 | 333 | 333 | 93 |
| Sans | Aligned | 770 | 374 | 339 | 339 | 103 |
| Sans | Erased question | 770 | 58 | 53 | 53 | 1 |
| Sans | Line camera forced | 770 | 374 | 340 | 340 | 103 |
| Serif | Direct | 770 | 349 | 345 | 345 | 95 |
| Serif | Next | 770 | 361 | 357 | 357 | 99 |
| Serif | Aligned | 770 | 354 | 350 | 350 | 100 |
| Serif | Erased question | 770 | 49 | 46 | 46 | 2 |
| Serif | Line camera forced | 770 | 354 | 350 | 350 | 100 |

The final column counts pages with two successful locations. The preceding columns count individual questions. The inputs are [earlier English and Chinese passages](../context-words/fresh.md) in two typefaces. We selected a camera using the actual image and counted misroutes. Forcing uses Aligned with the original line camera on every input. Sans sent 381 of 385 pages to the line camera. Serif sent 379 of 385 pages to the line camera.

The design required at least 99% correct camera selections in each printing. It missed this criterion in both. Forcing the line reader on all pages changed no net location count and added one correct spelling across the two renderings. The camera decision alone therefore cannot explain the remaining paragraph errors. The original deployments remain available.

## What qualifies for use

| Requirement | Passed |
| --- | ---: |
| Positive lower limits over both controls for masked representation learning | No |
| Shared deployment under 1% of the comparator's learned size | Yes |
| Correct camera use, both image controls, retention and size requirements | No |
| Earlier drawing criteria preserved | Yes |
| All conditions for matched quality | No |
| Hundredfold smaller at matched quality | No |
| Hundredfold faster at matched quality | No |

The parameter count clears the arithmetic threshold by a small margin. The more useful comparison starts with results for the same 256 scans. Aligned answered 90 exactly and Qwen3-VL-2B answered 187. Their median total times were 18.94 s and 184.12 s over three warm passes. The 9.72-fold saving came with a loss of 97 exact answers. On the 128 timed paragraph questions per printing, the median time ratios were 48.01 and 50.14. The corresponding spelling counts were 46 against 38 in sans serif and 48 against 37 in serif. All three passes gave the same counts. All three comparisons fall short of the full requirements.

The design used one 4090 D per run and 10,000 paired document draws. The scan and paragraph comparisons have different outcomes, so we never pool their scores. [Methods](protocol.md) include the camera threshold, retention margins and all comparisons to the larger reader. [The repeated calls](timing.md) use the same inputs and include the image reading. Answers and private page images stay in the local installation.

[DocVQA](https://arxiv.org/abs/2007.00398) · [LayoutLMv3](https://arxiv.org/abs/2204.08387) · [Parameter-efficient transfer](https://arxiv.org/abs/1902.00751)

### Reproduction note

The first paragraph run stopped before inference because both study plans used the same field name. [The recording fix](https://github.com/lachlanchen/EquiSymbol/commit/67a2469a) retains the two separate hashes. We replayed the original inputs with the same weights and scoring rules. All 3,080 earlier paragraph controls and the material answers in all 1,536 timed comparisons were reproduced in the [joint check](freeze.json).
