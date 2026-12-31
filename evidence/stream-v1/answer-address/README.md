# Answer, calculate or leave the line blank

One 26.7M-parameter model could quote the page, return a number absent from it and sometimes decline to answer. It fell short of replacing separate readers. In English the shared Page reader found exactly as many correct quotations as Joint, yet declined 15 fewer unsupported questions. The training comparison kept the same observations and changed how evidence affected a proposed action.

[Question and protocol](protocol.md) · [Nine verified identities](law.md) · [Source code](../../../research/answer_address/) · [Model](../../../equisymbol/addressed_reader.py) · [Inference](../../../equisymbol/responsive_page.py)

## What one reader learns

The page and question enter as sequences of visual marks. Type is drawn by the glyph encoder. A photograph enters through the Region camera, which can return source marks that have no reliable transcription. Each model uses 26,678,215 parameters in the trained reader, plus the fixed optical and rendering assets. Neither model calls a language service. Both use the same trained [Places](../paragraph-arithmetic/) body and the same evidence and script head from [Joint](../reading-windows/) at initialization.

A single network chooses among locations, small integers, numerical mentions, complements to 100, sums, absolute differences and a refusal. Arithmetic is executed by a fixed decimal operator. The choice of an operation and the location of each operand are learned. Different calculations that produce the same number share their probability. The printed response includes the most likely individual witness for that number. A refusal has no answer ink.

Page multiplies all positive action probabilities by one factor. Address takes evidence where the action starts. A calculation with two operands uses the geometric mean of their evidence. Both fits use two full passes over 162,549 training questions from SQuAD, DuReader, QuAC and CJRC and 68,897 from DROP. This includes 43,253 explicitly empty targets. The calibration partition contains 4,195 additional questions from training collections. No collection name or expected operation is supplied at inference.

| Reader | Updates | Fit s | Article loss | DROP loss | Peak GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Page | 26,128 | 836.6 | 1.911 → 1.560 | 1.185 → 0.994 | unrecorded |
| Address | 26,128 | 875.5 | 1.908 → 1.557 | 1.191 → 0.996 | 8.72 |

Fit time measures the optimization loop on one RTX 4090 D. The mean training losses include the auxiliary script loss. The first [Page run](interruption.json) wrote the final tensors and update ledger, then stopped at an overly strict reload test. A span ending beyond the last mark has zero probability, so its log probability is negative infinity. [The replay](page.json) reproduced this failure, checked the exact mask against start and end geometry and matched two independent reloads and the printed update intervals. No training step was repeated. Page time is the last printed interval endpoint, rounded to 0.1 s. Its GPU energy and peak allocation were lost. The board counters in that receipt cover the recovery alone. The [second fit](address.json) uses the same optimizer loop and the corrected check.

## A paired test on earlier development sets

| Source | Reader | Questions | Right answer | Right decline | Both | Exact % | F1 % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DROP, typed | Specialist | 9,536 | 6,513 | — | — | 68.30 | 71.28 |
| DROP, typed | Page | 9,536 | 6,552 | — | — | 68.71 | 71.69 |
| DROP, typed | Address | 9,536 | 6,525 | — | — | 68.42 | 71.28 |
| DROP, two images | Specialist | 383 | 257 | — | — | 67.10 | 69.81 |
| DROP, two images | Page | 383 | 256 | — | — | 66.84 | 69.60 |
| DROP, two images | Address | 383 | 257 | — | — | 67.10 | 69.74 |
| QuAC, two images | Specialist | 256 | 41 | 71 | 22 | 43.75 | — |
| QuAC, two images | Page | 256 | 41 | 56 | 18 | 37.89 | — |
| QuAC, two images | Address | 256 | 40 | 69 | 23 | 42.58 | — |
| CJRC, two images | Specialist | 248 | 80 | 105 | 66 | 74.60 | — |
| CJRC, two images | Page | 248 | 85 | 104 | 71 | 76.21 | — |
| CJRC, two images | Address | 248 | 82 | 99 | 63 | 72.98 | — |

The specialist is Places for DROP and Joint for the other two sets. DROP uses the original answer metric. QuAC and CJRC have equal numbers of answerable and unanswerable questions, with one of each per passage. The column headed Both counts passages on which both questions were answered correctly. Their exact score averages exact quotation and correct refusal rates. The quotations ignore whitespace. Failures count against the reader.

Address raised exact English answers by 4.69 points over Page, including 13 additional correct refusals and one fewer correct quotation. It lost eight answers in Chinese. The decision used the average change across the three pictured collections. Its interval included zero. Under the preset fallback we therefore evaluated Page for deployment. It missed the English retention and refusal requirements. The application keeps the separate readers. Choosing Address after inspecting the languages would change the rule.

| Source | Page − specialist | Address − specialist | Address − Page |
| --- | ---: | ---: | ---: |
| DROP, typed | 0.41 [-0.20, 1.02] | 0.13 [-0.51, 0.76] | -0.28 [-0.73, 0.17] |
| DROP, two images | -0.26 [-3.39, 2.87] | 0.00 [-3.13, 3.13] | 0.26 [-1.57, 2.09] |
| QuAC, two images | -5.86 [-10.94, -0.78] | -1.17 [-6.64, 4.30] | 4.69 [1.17, 8.20] |
| CJRC, two images | 1.61 [-2.42, 6.05] | -1.61 [-6.05, 2.82] | -3.23 [-5.65, -0.81] |

The equal-collection mean change on the three pictured tests was 0.57 [-0.97, 2.09] percentage points, Address minus Page. Intervals use 10,000 draws of complete passage groups within each set. The registered choice was **Page**. The requirements for optional use were not met. These point tolerances do not establish equivalence.

On 274 DROP paragraphs with a single-span question and a second question requiring a value absent from the page and question, both first eligible questions were answered correctly 162, 156 and 160 times by Places, Page and Address respectively.

The [inspection list](inspection.json) identifies the first observed success and miss for each source, input and predicted action where present. The selected reader had successes and errors for all six positive actions on both forms of DROP. The index refers to protected records with the received question and passage marks, returned packets and operand locations. We publish the indices and checksums without the source text.

## Change the source image

| Source | Reader | Questions | Right page | Other page | Change in points |
| --- | ---: | ---: | ---: | ---: | ---: |
| DROP, two images | Specialist | 383 | 257 | 30 | 59.27 [53.39, 64.92] |
| DROP, two images | Page | 383 | 256 | 25 | 60.31 [54.45, 65.89] |
| DROP, two images | Address | 383 | 257 | 21 | 61.62 [55.87, 67.10] |
| QuAC, two images | Specialist | 128 | 41 | 0 | 32.03 [24.22, 39.84] |
| QuAC, two images | Page | 128 | 41 | 0 | 32.03 [24.22, 39.84] |
| QuAC, two images | Address | 128 | 40 | 0 | 31.25 [23.44, 39.06] |
| CJRC, two images | Specialist | 124 | 80 | 0 | 64.52 [55.65, 72.58] |
| CJRC, two images | Page | 124 | 85 | 0 | 68.55 [60.48, 76.61] |
| CJRC, two images | Address | 124 | 82 | 0 | 66.13 [57.26, 74.19] |

These comparisons count only questions with a positive answer on the original page. Each alternate page belongs to a different group. It can contain incidental support for the original answer.

## Can the same question be answered in both formats?

We paired the [observations](modalities.json) by question ID after fixing the selection rule. Type and Image are the successes for each format. The final four columns partition the questions. The last two groups overlap. New value is the previously defined subset requiring a value that occurs in neither the passage nor the question. Neither string excludes every question for which the passage or question occurred in the supervised lessons under the normalization below.

| Subset | Reader | Questions | Type | Image | Type only | Image only | Both | Neither |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All | Places | 383 | 255 | 257 | 2 | 4 | 253 | 124 |
| All | Page | 383 | 255 | 256 | 2 | 3 | 253 | 125 |
| All | Address | 383 | 255 | 257 | 2 | 4 | 253 | 124 |
| New value | Places | 70 | 60 | 61 | 0 | 1 | 60 | 9 |
| New value | Page | 70 | 60 | 61 | 0 | 1 | 60 | 9 |
| New value | Address | 70 | 60 | 61 | 0 | 1 | 60 | 9 |
| Neither string | Places | 313 | 204 | 205 | 2 | 3 | 202 | 106 |
| Neither string | Page | 313 | 203 | 203 | 2 | 2 | 201 | 108 |
| Neither string | Address | 313 | 205 | 205 | 2 | 2 | 203 | 106 |

On the 70 questions requiring a new value, each reader got 60 right through both routes. On all 383, Page missed just two answers through images that it got right through type. It missed 125 through both. Perfectly recovering its typed successes would still leave most of those errors unexplained.

For completeness, these are the retained counts and exact answers when neither string was found. The first column of successes uses a different specialist in each study.

| Source | Questions | Passages | Specialist | Page | Address |
| --- | ---: | ---: | ---: | ---: | ---: |
| DROP, type | 6477 | 563 | 3937 | 3975 | 3952 |
| DROP, pictured | 313 | 172 | 205 | 203 | 205 |
| QuAC, pictured | 256 | 128 | 112 | 97 | 109 |
| CJRC, pictured | 248 | 124 | 185 | 189 | 181 |

## Repeated strings and computation

| Source | Questions | Same passage | Same question | Both together |
| --- | ---: | ---: | ---: | ---: |
| DROP, typed | 9536 | 174 | 2900 | 1 |
| DROP, two images | 383 | 8 | 64 | 0 |
| QuAC, two images | 256 | 0 | 0 | 0 |
| CJRC, two images | 248 | 0 | 0 | 0 |

The counts use exact normalized strings in the combined 231,446 supervised lessons. Repeated passages count once per question. Pretraining, parallel editions, partial reuse and paraphrases are outside that test.

Both heads saw the same observed page and question. The batched typed run took 36.7 s. The 1,774 pictured trials, including displacement, took 691.6 s in total. These clocks cover both models and shared preparation. The [image check](freeze.json) verified 5,783 unique packets. The [recount](verification.json) checked 22,620 outcomes and 22 intervals.

The development panels had already informed the reader design. A photograph here means a controlled rendering of the input. The bootstrap represents resampling of passages under these fitted weights. It excludes training variability. See the [restoration record](restore.md) for the saved state, failed pre-answer launch and exact checks. The independent recount initially received the expected digest as a one-element list. We corrected its command-line argument and ran it on the unchanged result 59f9db9f.

[Course](course.json) · [Resource check](preflight.json) · [Calibration](calibration.json) · [Recorded output](read.json) · [Results](result.json) · [First cases](inspection.json)
