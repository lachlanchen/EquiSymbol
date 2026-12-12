# What the sentence tells us about one unfamiliar drawing

We replaced a single Chinese character in each of 636 held Wikipedia passages with a corresponding historical drawing. The image reader alone identified the intended character 477 times. Scoring the drawing together with its neighbours raised that count to **605 of 636 (95.1%)**. The reader changed 130 errors into correct answers and introduced two errors. Its 20.1 percentage point advantage had a paired 95% interval of 16.7–23.8 points, resampling the 356 distinct character identities.

Each case combines independently sourced material in a new layout. All 356 characters have entries in the classifier. We supply the cell boundaries and the 24 characters before and four characters after the picture. This measures recognition under those conditions. It gives no estimate of performance on previously unknown writing systems or uninterrupted ancient pages.

| Evidence available | Correct out of 636 | Full reader gains | Full reader losses | Difference, percentage points (95% interval) |
| --- | ---: | ---: | ---: | ---: |
| First single-token proposal from the prefix | 318 | 288 | 1 | 45.1 (40.1–50.1) |
| Image | 477 | 130 | 2 | 20.1 (16.7–23.8) |
| Image with prefix | 587 | 19 | 1 | 2.8 (1.5–4.3) |
| Real image with another passage | 263 | 343 | 1 | 53.8 (49.3–58.4) |
| Real passage with another image | 249 | 359 | 3 | 56.0 (51.5–60.7) |
| Image with both sides | 605 | — | — | — |

The eight strongest visual candidates contained the answer 556 times. Adding up to four language proposals raised coverage to 611, leaving 25 impossible cases and six ranking errors. Correct totals by image collection were 413/437 for EVOBC, 154/161 for Hanziyuan and 38/38 for OBIMD. Almost all intended characters use a single token (634/636).

The [fixed rule](fit.json) adds the image logit, log probability of the proposed spelling after the left context, and 0.75 times the log probability of the following four characters. The same native 79.5M-parameter checkpoint at update 57,344 scores every reading. It uses no external language assistant. The [frozen responses](freeze.json) preceded [scoring](test-result.json). The complete comparison including exchanges took 1,485 seconds on one CPU core. A single intact read took a median 0.776 seconds. Maximum cached versus direct discrepancy was 0.000036 nats.

The [protocol](plan.md) required improvements over the first prefix proposal, visual reading and both exchanges. All four lower bounds exceeded zero. The [workbench](../desk/README.md) offers a separate contextual reading. It keeps the output image intact, displays the proposed text alongside it and exposes the component scores. A [browser replay](../desk/reading.json) checks five actual input files including both directions of change. The underlying passages and plates remain local.

[Development](dev.md) · [Test roster](test.json) · [Prediction code](../../../research/fit_stream_context.py) · [Recount](../../../research/grade_stream_context.py)
