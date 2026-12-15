# Can the reader point to a new drawing on an unfamiliar page?

The strongest [earlier result](../) came from rotating four unlabelled drawings through two answer sites and two distractors. The reader had to select the original pixels at the right site, with the right extent, for both questions in every rotation. A single error disqualified the page. On new Chinese pages, changing the training objective improved individual selections but **none of the four readers solved a whole page**. The [separate English follow-up](drop/) also missed the predeclared threshold.

## Chinese case descriptions

Of 1,000 development descriptions in [CJRC](https://github.com/china-ai-law-challenge/CAIL2019), 635 families survived screening. The [selection](inputs.json) retained 128 different cases from 93 distinct headings, with at most three cases per heading. Both questions and the passage had to fit without clipping. We screened other training and evaluation material for shared normalized questions or 64-character runs. This derived task scores the position and extent of the original pixels. It does not assess legal conclusions.

| Frozen reader | Correct of 1,024 | Both correct of 512 rotations | All eight of 128 pages | Erased question, of 1,024 | Original text, of 256 |
|---|---:|---:|---:|---:|---:|
| Original | 14 | 1 | 0 | 0 | 10 |
| Repeated text | 15 | 0 | 0 | 0 | 7 |
| Mean exchange loss | 211 | 23 | 0 | 40 | 6 |
| Largest exchange loss | 258 | 39 | 0 | 74 | 8 |

Compared with mean loss, the largest loss recovered 47 extra drawings, a gain of 4.59 percentage points (paired 95% interval 2.08 to 7.14). This secondary measure pools eight trials per page. The 10,000 draws resampled case headings together and kept page weights. All three primary intervals for complete recovery were exactly zero. The repeated-text comparison on unmodified passages met the retention threshold, with an interval of −1.24 to +2.10 points. Even so, exact answers on the original text were rare.

Of 1,024 choices by the largest-loss reader, 352 began in the right place, 404 had the correct extent and 416 contained the right drawing. In 158 cases the reader returned that drawing with extra material. Restricting the choices to one cell with prior knowledge of the answer length recovers 476 requests and 8 complete pages. This diagnostic changes the task. Even with the extra information, 548 individual choices land at the wrong site.

## English coreference

Just one of 454 [Quoref](https://aclanthology.org/D19-1606/) development passages met the [joint criteria](protocol.md). With one page we make no inference. The two exchange-trained readers each got 2 of 8 selections right, the other two got zero, and none solved the page or either original question. We preserved this result and [specified a separate sampling plan](drop/protocol.md) before examining eligibility on DROP.

## Reproduction and limits

All four [terminal readers](../../) were frozen before enrollment. The [joint output record](freeze.json) covers 2,322 requests, including intact text and width-matched erased questions. One RTX 4090 D took 21.05 seconds for production, with 118,628,352 bytes of peak allocated device memory. The [independent check](verified.json) covered 9,288 returned strips and 435,106,176 legal interval scores before [grading](result.json). Enrollment, output and grading scripts are in [research](../../../../../../../research/), under the names `reserve_external_drawing`, `emit_external_drawing`, `check_external_drawing` and `grade_external_drawing`. Public results contain aggregates. The underlying questions, addresses and per-case records stay private. No claim depends on recognizing a historical sign by name.
