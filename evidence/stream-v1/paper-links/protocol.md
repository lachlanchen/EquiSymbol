# Does a question change the weight of a passage?

On [whole papers](../printed-lines/), a camera that read ordinary printed letters accurately still returned only 24 supporting first passages on 149 questions. In the [separate report exercise](../printed-lines/application.md), it pointed to the numeral on a title page when asked for a model name. The number was real. The mistake was choosing that region. A model trained on publisher fields can assign large scores to isolated print without any visual connection to the question. A rule against numbers would also hide legitimate answers. Can the architecture remove source-only preferences without knowing a page type or throwing away short passages?

## One change

Use the same 40 shape-derived measurements, two hidden layers and nonlinearities as [Match](../scientific-reading/). Score candidate region i with a difference of two energies from one network. The first reads the actual local cross-measurements and the context. The second holds the context, source and question characteristics fixed and removes all direct interactions between question and region. The erased coordinates are 0 through 14 and 39, zero based in [the public definition](../../../equisymbol/paper_index.py). In particular, the preceding region, following region, likely heading and first-field controls remain identical in both calls. Subtract the second score from the first before the document softmax. This is an intervention in the feature array, with no extra reference question.

Any score depending only on what is held fixed cancels. With no direct connection the region scores zero. It can still be ranked, including under a tie, and the surrounding context still matters through interactions. A learned intercept on the last output has zero gradient in exact arithmetic. Keep the same architecture and count it in full. Reuse the training table of visual measurements, evidence targets, mask, seed, initialization and order from Match. Run the identical optimizer, learning-rate schedule, 24 epochs and every update once. Use only the final weights. No new question, passage, answer, control sample or rendering enters training.

Use these matched controls on identical observations.

* Match, the unmodified primary baseline.
* Subtract at inference only, retaining the original weights.
* Omit subtraction at inference only, retaining the new weights.
* Score Match with a prior proportional to the number of marks in the passage, floored at one mark. This parameter-free control adds the natural logarithm of that number to the logit. It tests whether a simple preference for longer regions suffices.
* The earlier fixed visual BM25 on the same glyphs.
* For the new reader and Match, rotate distinct questions within each paper under the same rule as before. Score these only for evidence.

## Application sample

Use the next 56 QASPER development articles in the [frozen paper order](../paper-on-desk/protocol.md), positions 89 through 144 inclusive counting from one. Keep each full public PDF, all questions in original order and all failures. These questions were already studied with supplied fields. Only the original full-document renderings are new. Read a single copy per registered address following [arXiv guidance](https://info.arxiv.org/help/robots.html) and the earlier request policy. Require a minimum of 30 seconds between starts, at most one request in flight, no retries, stop on refusal or throttling. No mass collection or redistribution. A lightweight one-CPU, 1 GiB source client does not run a model. It can run while the independent no-document study is in progress.

Use the fixed Lines camera, columns, glyph cuts, original visible questions and Root short-answer network. Every score comes from the raster or a proposed glyph. No hidden PDF strings, aliases, titles from other files or source identifiers enter a model. Use the public engine's page limits. Each arm chooses five regions by stable descending score, and the same short reader receives the first. Share computation for identical requests. Record failed fields, answers, original evidence, all six complete score vectors, selected positions and emitted glyphs privately. Freeze all output before opening the grading layer. Follow the registered partial spatial, strict, same-annotation, answer and displacement tests from the Lines study unchanged. Preserve all denominators. A missing article contributes zero hits and zero answer credit on every arm. A location-free numerical diagnostic counts how often a first choice with at most four marks has no positive direct feature. This is never a filter.

## Decision

A better passage list requires at least 40 papers with locatable evidence and strictly positive lower limits on paper-equal first-five success relative to Match and relative to the displaced question. Require no reduction beyond 2 percentage points in the lower limits for first-place evidence and for same-annotation joint exact answer and first evidence, relative to Match. Use 10,000 PCG64 paper resamples, seed 30270115, two-sided 95% percentile limits with original paper order. Report pooled counts too. An independent benefit from learning requires a separate positive lower limit over subtraction at inference alone. Compare the other controls descriptively, with the same intervals. If qualified, verify actual application parity before promotion. No fallback selection among controls. Leave Lines with Match in place on failure.

On the three [reference reports](../printed-lines/whole.md), repeat the previous 24 typed questions without changing the application key. This is strictly a failure analysis on already examined material and cannot decide promotion. Record what happens to the first short hit and first miss. No new companion generation here.

Budget one model job at a time, one CPU, 11 GiB host or 20 GiB with GPU 0, less than 23 GiB allocated on the 4090 D, no process swap. Allow 90 minutes for source retrieval, 30 minutes for the one fit, up to 210 minutes per other stage. Allow 8 GiB additional storage. Preserve input and output archives in the private workspace. Public records carry checksums and aggregate outcomes.
