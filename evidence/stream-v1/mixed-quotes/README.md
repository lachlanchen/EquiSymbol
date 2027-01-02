# Words and drawings on the same page

The same question drew an answer in words on one printing and a picture on another. Each article had two questions. Change answered all four requests correctly on **39 of 338** articles, up from 10 for the quotation writer. It recovered 545 of 676 drawings but only 237 of the 676 word answers. We keep the automatic choice experimental.

[Protocol](protocol.md) · [Training](method.md) · [Question control](observation.md) · [Proofs](theory.md) · [Scores](result.json) · [Independent recount](check.json)

## The same question can require two kinds of reply

We used the four-language, four-position articles of the [earlier drawing study](../ink-in-context/printing.md). Each [MLQA](https://arxiv.org/abs/1910.07475) passage has two questions. We replaced one answer with a drawing and left the other in print. On a second rendering the drawing moves to the other answer and the original words return. Two more illustrations remain in the paragraph. This gives 338 article and language pairs, 676 images and 1352 requests. These are new layouts of previously studied material. The model received no labels for language or answer form. Exposure to the original articles in pretraining is unknown.

All methods see only the page pixels and one question. Writer quotes with local marks or declines. The other three can also select a drawing directly. Before scores each candidate from the page prefix alone. After uses the end of the question. Change learns from the difference between those observations. A selected drawing has to come from the requested location with its ink intact. It can also be written by Writer. Word answers need a verifiable source interval, a natural end and a match after NFKC and removal of whitespace. Literal counts require the original spelling.

| Method | Words /676 | Literal | Drawing /676 | Both /676 | All four /338 | New | Lost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Writer | 269 | 231 | 132 | 56 | 10 | 0 | 0 |
| Before | 204 | 176 | 214 | 39 | 7 | 88 | 71 |
| After | 236 | 202 | 547 | 189 | 34 | 420 | 38 |
| Change | 237 | 203 | 545 | 195 | 39 | 416 | 35 |

Both counts printings with two exact answers. All four counts articles with both printings correct. New and Lost count changes in single answers against Writer.

| Change versus | Article gains | Article losses | Points | 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Writer | 29 | 0 | 8.58 | 5.85 to 11.56 |
| Before | 32 | 0 | 9.47 | 6.45 to 12.65 |
| After | 7 | 2 | 1.48 | -0.29 to 3.25 |

We sampled the 307 linked articles with replacement 10,000 times. All translations of each sampled article entered together. The primary unit is an article in one language, with four required answers. The improvement over Writer was 8.58 percentage points, with a 95% interval of 5.85 to 11.56. The matching gain against Before shows the value of letting the choice depend on the question. After also saw the question. Its comparison with Change leaves the benefit of subtracting the earlier observation uncertain.

## From the photographed page

| Subset | Cases | Groups | Camera | Located | Writer | Before | After | Change | Words | Drawings |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 338 | 307 | 675 | 670 | 10 | 7 | 34 | 39 | 237 | 545 |
| lang-de | 64 | 64 | 128 | 126 | 0 | 0 | 3 | 3 | 36 | 95 |
| lang-en | 128 | 128 | 256 | 256 | 10 | 7 | 23 | 28 | 123 | 218 |
| lang-es | 64 | 64 | 128 | 126 | 0 | 0 | 1 | 1 | 24 | 100 |
| lang-zh | 82 | 82 | 163 | 162 | 0 | 0 | 7 | 7 | 54 | 132 |
| script-latin | 256 | 242 | 512 | 508 | 10 | 7 | 27 | 32 | 183 | 413 |
| script-zh | 82 | 82 | 163 | 162 | 0 | 0 | 7 | 7 | 54 | 132 |

Camera and Located count the chosen script and the target at its true address, out of two pages per case. The next four columns require four correct answers. Words and Drawings give single hits under Change, two opportunities of each kind per case. The camera chose the intended script in 675 of 676 printings. It found the actual target in 670. The gains on whole articles were concentrated in English. The selector was fitted on English and Chinese, while Spanish and German used the same letter camera. The replaced words still occurred elsewhere in 102 printings. Each question was issued separately.

## What the selector learns

We trained the camera choice on 3,472 earlier page images. For the answer choice 3472 training pairs were admitted. The reader uses 1,152 measurements of attention per occurrence. Each is the scaled inner product of a query and a key at a particular head. Holding the writer at score zero gives each occurrence a score relative to writing. A learned intercept can change the combined probability of returning a picture while leaving the ranking among pictures untouched.

| Method | Questions scored | Fit hits | Iterations | Gradient | Wrong pointers on words | Drawing by Writer | P(write) words | P(write) drawings |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Writer | 1352 | — | — | — | 0 | 132 | 1.000 | 1.000 |
| Before | 1352 | 3437 | 180 | 0.0000521 | 161 | 92 | 0.457 | 0.457 |
| After | 1352 | 6534 | 154 | 7.38e-7 | 117 | 0 | 0.737 | 0.111 |
| Change | 1352 | 6545 | 138 | 8.98e-7 | 119 | 0 | 0.746 | 0.114 |

Drawing by Writer counts correct drawings through the ordinary writing route. The two rightmost columns average the assigned probability of leaving the decision to Writer over the measured branch choices. In the prefix control the selector cannot distinguish the two questions on one image. Writer can still see each question. The earlier and later observations computed with different prompt sizes could differ by as much as 0.5414 in one coordinate. Measuring Before in isolation made both prefixes identical for all 676 question pairs. This fit reached the 180-iteration limit. Change and After converged. Each option fits 1,153 shared scalars using 6,944 training questions on 3,472 pages with 6,931 candidate positions in total. The prefix bound explains the point of the control, independently of this optimization limit.

| Action | Correct branch | Correct action | Direct | Stopped | Empty | Capped | Changed | Exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Writer | 676 | 676 | 0 | 1351 | 402 | 1 | 0 | 401 |
| Before | 676 | 637 | 322 | 1352 | 311 | 0 | 322 | 418 |
| After | 1176 | 1106 | 734 | 1352 | 104 | 0 | 734 | 783 |
| Change | 1164 | 1102 | 726 | 1352 | 104 | 0 | 726 | 782 |

The designated branch for a drawing is the pointer. Correct action also requires its designated position. Stopped includes a single selected mark. Changed counts recorded answer changes relative to Writer. All requests remain in the overall counts.

## Decision and checks

Change selected a drawing on 119 requests for words. That lost 32 otherwise exact quotations. Even a perfect choice between a drawing and this unchanged writer could give at most **269** exact word answers. The required minimum was 338. A new reader must improve its ability to locate the printed words. Adjusting only the threshold for pointing cannot be sufficient.

We checked 5,408 outcomes including failures, verified selections and the returned ink, and independently recounted all answers. The comparison runs the ordinary writer even if it will return a pointer. It also executes the shorter prefix in isolation for Before. The clocks include this work. The figures give peak host memory for each process group and peak device allocation for CUDA phases on one RTX 4090 D. Device energy includes other activity on that board.

| Stage | Wall s | CPU s | Host GiB | Device GiB | Board Wh |
| --- | ---: | ---: | ---: | ---: | ---: |
| [print](print.json) | 15.14 | 15.02 | 1.10 | — | — |
| [teach](teach.json) | 95.76 | 95.38 | 1.31 | — | — |
| [observe](observe.json) | 209.81 | 192.76 | 6.13 | 9.59 | 14.36 |
| [fit](fit.json) | 19.11 | 18.83 | 1.92 | — | — |
| [read](read.json) | 342.94 | 342.52 | 1.26 | — | — |
| [write](write.json) | 556.72 | 540.47 | 6.47 | 9.59 | 21.31 |
| [reopen](reopen.json) | 374.81 | 374.41 | 1.94 | — | — |
| [result](result.json) | 1.85 | 1.83 | 0.91 | — | — |
| [check](check.json) | 0.61 | 0.61 | 0.60 | — | — |

[Model](../../../equisymbol/mixed_quotes/) · [Source, fitting and evaluation](../../../research/mixed_quotes/)

The first check used the display dictionary to read the submitted spelling. That dictionary supplied 〃 at an unnamed position on seven distinct reply strips, affecting 14 arm records. The [corrected check](https://github.com/lachlanchen/EquiSymbol/commit/0209a6cf) reconstructed both the exact packet and the original string from the actual writing alphabet. No reply changed. The full replay verified 369,810 cells on 676 pages, 38,363 returned marks and 1,782 direct selections. The largest difference in rederived scores and probabilities was 2.23 × 10⁻¹⁴ or less.

## Try the reader on a sign

[Setup and replay](application.md) · [Inspection record](application.json) · [All inputs and answers](examples/)

On one picture, ask 北門的印記是什麼？ to get the actual sign and 北門在星期幾開放？ to get the weekday. The [desktop](examples/desktop-zh-0.png) shows the cut and the location. The [phone view](examples/phone-en-1.png) shows a word answer. Pick **Paragraph · Experimental** in the separate app and leave the expected answer format unspecified.

| Script | Version | Question and image | Reader | Action | Output | Exact | Glyphs |
| --- | --- | --- | --- | --- | --- | --- | --- |
| EN | 1 | [What is the seal at the north gate?](examples/en-0.png) | letters | select | one unnamed glyph | yes | [open](examples/en-0-0-answer.eqr) |
| EN | 1 | [On which day does the north gate open?](examples/en-0.png) | letters | write | Monday | yes | [open](examples/en-0-1-answer.eqr) |
| EN | 2 | [What is the seal at the north gate?](examples/en-1.png) | letters | select | one unnamed glyph | yes | [open](examples/en-1-0-answer.eqr) |
| EN | 2 | [On which day does the north gate open?](examples/en-1.png) | letters | write | Friday | yes | [open](examples/en-1-1-answer.eqr) |
| ZH | 1 | [北門的印記是什麼？](examples/zh-0.png) | strokes | select | one unnamed glyph | yes | [open](examples/zh-0-0-answer.eqr) |
| ZH | 1 | [北門在星期幾開放？](examples/zh-0.png) | strokes | write | 星期一 | yes | [open](examples/zh-0-1-answer.eqr) |
| ZH | 2 | [北門的印記是什麼？](examples/zh-1.png) | strokes | select | one unnamed glyph | yes | [open](examples/zh-1-0-answer.eqr) |
| ZH | 2 | [北門在星期幾開放？](examples/zh-1.png) | strokes | write | 星期五 | yes | [open](examples/zh-1-1-answer.eqr) |

The four notices are authored examples. The historical signs are public-domain drawings of 樊 in [bronze](https://commons.wikimedia.org/wiki/File:%E6%A8%8A-bronze.svg) and [seal](https://commons.wikimedia.org/wiki/File:%E6%A8%8A-seal.svg) scripts. The signs have an assigned use on these notices. This exercise does not test their etymology. Between versions, the north and south gates exchange both their opening days and their pictured signs. We leave the two questions in each language unchanged. A drawing answer requires the actual requested rectangle and the same pixels. A day needs a completed match. We keep the returned glyphs even when the day or picture is wrong.

Across the eight calls, 8 gave the requested reply and 8 reproduced their original decisions from the two saved streams. On the first version we also printed the questions (4/4 correct). With typed text we used A and B at the signs (4/4 correct). These are authored checks of the interface. The article test above determines the release decision.

In a separate deployment check the app repeated 32 prior article questions, including every failure. All applicable fields match the archived run. answer 32/32, bound 32/32, citation 32/32, drawing positions 32/32, mode 32/32, page 32/32, question 32/32, route 32/32, script 32/32, status 32/32, stop 32/32.

The application restored the projected 4B model in 37.78 seconds. The complete replay took 91.02 seconds. The browser made 14 local requests. The first launch stopped before loading because the installer had checked for identical results between the earlier study’s different batch sizes. The application verifies reproduction within each recorded schedule. All 16 of the earlier drawing requests also matched across batch sizes. Four other earlier replies differed. Those comparisons remain [in the original record](../glyph-studio/). The mixed reader stays separate from the default release.

From the prepared training checkout, start the separate application with `tools/ilm-paragraph`. To repeat a pictured question from a terminal, use a new output directory.

```bash
tools/ilm-paragraph --paragraph --file evidence/stream-v1/mixed-quotes/examples/zh-0.png \
  --question '北門的印記是什麼？' --out ./north-gate
```

An EQR file stores the original and interpreted images. An object-replacement mark in the text view can stand for a real shape in that file. Use the source and citation layers to inspect the selected location.
