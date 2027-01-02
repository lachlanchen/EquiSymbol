# Reading a word boundary from the ink

Restoring spaces raised the number of correctly located Vietnamese answers from **60 to 94 of 256**. The learned layer added 1,409 parameters to a frozen optical reader. A threshold on the original space scores already reached 93 of 256. Learning improved transcription over that threshold in all three languages. The answer comparisons do not establish a further gain over the threshold.

[Comparison plan](protocol.md) · [Geometry and proof](geometry.md) · [Frozen camera](../letter-parts/) · [Outcomes](result.json) · [Second count](check.json) · [Edit limits](limits.json)

## A small visual decision

The earlier [letter reader](../letter-parts/) recognised six previously unseen accent combinations. Its largest remaining source of error was a missing space. In one optimal alignment of the Vietnamese pages, [10,238 of 10,980 edits](../letter-parts/spacing.json) were deleted spaces.

We froze that 2,004,141-parameter reader. Every proposed mark and existing space stays in order. Between neighbours, the new layer can give a valley of light pixels its own place in the sequence. The two marks retain their original centre pixels. An unknown mark keeps its entire crop. The change needs no word list, spelling correction or indication of the language. All three readings use the same pixels.

We drew 12,288 training lines from 7,652 sentences and 2,048 calibration lines from 1,168 further sentences in the earlier [Universal Dependencies collections](../letter-parts/training.md). Three languages and eight typefaces share one predictor. Windows can repeat with different sizes and distortions. The six combinations ó, ü, à, ả, ế and ợ were absent again. We aligned the two nonspace letters on either side of each site to adjacent letters in the original sentence. Only eligible sites with both matches contribute to learning.

| Sample | Proposed pairs | Unaligned | Space present | Blocked | Available | Positive |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Training | 560,523 | 9,940 | 82,629 | 148,385 | 319,569 | 32,940 |
| Calibration | 93,263 | 1,759 | 13,962 | 24,299 | 53,243 | 5,377 |

The single threshold uses the peak log odds of a space against a blank frame. The network uses 26 features including intervals of low ink at four levels and the scale of neighbouring gaps on the line. It has two hidden layers of 32 and 16 units. Training took 5,008 AdamW updates, with no updates to the optical network or the answer model. Both cutoffs minimise errors on the calibration sample. Among 53,243 decisions the original missed 5,377 spaces, the threshold made 581 errors and the learned layer made 16. The latter adds 1,409 parameters and a 6,404-byte state.

## Answering from unseen titles

The [new sample](population.json) contains 128 MLQA test articles per language. We excluded earlier development titles within each language, previously selected question identifiers and known overlaps with training or earlier readings. The same article can cross languages. Pairs of collections share 1, 1, 2 article identifiers for German–Spanish, German–Vietnamese and Spanish–Vietnamese respectively. General pretraining exposure is unknown. These are machine renderings in Liberation Sans and Serif. They do not test phone photographs.

Each row has 256 page and question pairs, with both views of every title. Edits per hundred count letters and spaces. Missed and Extra count deleted and inserted spaces in a minimum-cost alignment. Held gives the number of retained instances of the six excluded letters. Present measures the availability of a reference answer in the proposed reading. Exact requires a complete stopped answer after normalisation. Located additionally requires overlap of at least 0.8 with an occurrence on the original page, measured over nonspace character centres.

| Language | Rule | Characters | Edits | Per 100 | Missed | Extra | Held | Present | Exact | Located | Word F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| German | Original | 120,920 | 638 | 0.528 | 359 | 0 | 494/494 | 244 | 99 | 99 | 0.540 |
| German | Threshold | 120,920 | 462 | 0.382 | 0 | 179 | 494/494 | 243 | 96 | 96 | 0.520 |
| German | Learned | 120,920 | 297 | 0.246 | 0 | 16 | 494/494 | 248 | 100 | 100 | 0.537 |
| Spanish | Original | 130,484 | 1,494 | 1.145 | 1,014 | 0 | 956/956 | 223 | 69 | 69 | 0.589 |
| Spanish | Threshold | 130,484 | 670 | 0.513 | 3 | 187 | 956/956 | 231 | 69 | 69 | 0.596 |
| Spanish | Learned | 130,484 | 484 | 0.371 | 1 | 6 | 956/956 | 242 | 70 | 70 | 0.605 |
| Vietnamese | Original | 128,518 | 10,890 | 8.474 | 10,203 | 0 | 5026/5050 | 131 | 60 | 60 | 0.461 |
| Vietnamese | Threshold | 128,518 | 826 | 0.643 | 62 | 90 | 5026/5050 | 227 | 93 | 93 | 0.634 |
| Vietnamese | Learned | 128,518 | 683 | 0.531 | 6 | 3 | 5026/5050 | 230 | 94 | 94 | 0.643 |

The new layer inserted 11,616 spaces in 1,536 fields. Vietnamese supplied 10,214 of those additions. In a [descriptive count of the transitions](transitions.json), the number of Vietnamese readings containing a reference answer rose from 131 to 230. Of the 99 newly available answers, 28 were correctly located and **71 were missed**. Among the 131 previously available ones there were 16 new successes and ten losses. The camera changes the question as well as the passage. This breakdown cannot attribute the change to one side.

### Paired differences

Positive values favour the first rule. Error reduction is in edits per hundred characters. Answer differences are percentage points. F1 is on a 0–100 scale. We used 10,000 paired draws of whole articles within each language, retaining both printings. Brackets give two-sided 95% percentile intervals. Win and loss counts are individual changes in correctly located answers.

| Language | Rules | Error reduction | Exact | Located | Win / loss | Word F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| German | Learned − original | +0.28 [+0.23, +0.33] | +0.39 [−1.56, +2.34] | +0.39 [−1.56, +2.34] | 4 / 3 | −0.23 [−2.07, +1.53] |
| German | Learned − threshold | +0.14 [+0.11, +0.16] | +1.56 [−0.39, +3.91] | +1.56 [−0.39, +3.91] | 5 / 1 | +1.73 [+0.22, +3.48] |
| German | Threshold − original | +0.15 [+0.09, +0.20] | −1.17 [−3.91, +1.56] | −1.17 [−3.91, +1.56] | 4 / 7 | −1.96 [−4.32, +0.20] |
| Spanish | Learned − original | +0.77 [+0.66, +0.90] | +0.39 [−1.56, +2.73] | +0.39 [−1.56, +2.73] | 3 / 2 | +1.58 [+0.29, +2.98] |
| Spanish | Learned − threshold | +0.14 [+0.12, +0.17] | +0.39 [+0.00, +1.17] | +0.39 [+0.00, +1.17] | 1 / 0 | +0.94 [+0.18, +1.94] |
| Spanish | Threshold − original | +0.63 [+0.51, +0.76] | +0.00 [−1.56, +1.56] | +0.00 [−1.56, +1.56] | 2 / 2 | +0.64 [−0.45, +1.75] |
| Vietnamese | Learned − original | +7.94 [+7.55, +8.33] | +13.28 [+6.64, +20.31] | +13.28 [+6.64, +20.31] | 44 / 10 | +18.15 [+12.46, +23.75] |
| Vietnamese | Learned − threshold | +0.11 [+0.09, +0.13] | +0.39 [−0.78, +1.95] | +0.39 [−0.78, +1.95] | 2 / 1 | +0.91 [−0.62, +2.59] |
| Vietnamese | Threshold − original | +7.83 [+7.44, +8.21] | +12.89 [+6.25, +19.53] | +12.89 [+6.25, +19.53] | 44 / 11 | +17.24 [+11.70, +22.78] |

Against the original reader, the Vietnamese gain was 13.28 percentage points [6.64, 20.31]. German and Spanish both gained a single located answer. The threshold comparison shows why the quality of an optical transcription and the quality of an answer need separate tests. The learned layer saved another 143 edits over the threshold on Vietnamese. Its two gains and one loss on answers were all on readings that had the required wording in both versions.

With typed fields we ask once per article. For the displacement control we pair the same question with a different passage from the same language in the same typeface. The original and displaced printings here use the learned layer.

| Language | Typed | Image | Displaced | Image − displaced (pp) |
| --- | ---: | ---: | ---: | ---: |
| German | 50/128 | 100/256 | 0/256 | +39.06 [+30.86, +47.66] |
| Spanish | 37/128 | 70/256 | 0/256 | +27.34 [+19.92, +35.16] |
| Vietnamese | 52/128 | 94/256 | 0/256 | +36.72 [+28.52, +44.92] |

## What remains reachable?

The [spacing identity](geometry.md) gives the exact minimum edit distance with free placement of spaces. We imposed three further restrictions in order and recovered an attaining transcript each time. Internal allows at most one space at each internal boundary. Preserve keeps the original spaces. Physical restricts additions to separable intervals of the original ink. Achieved and Original give the actual edit totals on the same fields. Left is the difference between the learned total and the physical minimum. Recovered is the share of physically removable edits recovered.

| Language | Fields | Free | Internal | Preserve | Physical | Achieved | Original | Left | Recovered |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| German | 512 | 279 | 279 | 279 | 279 | 297 | 638 | 18 | 94.99% |
| Spanish | 512 | 477 | 477 | 477 | 477 | 484 | 1494 | 7 | 99.31% |
| Vietnamese | 512 | 674 | 674 | 674 | 674 | 683 | 10890 | 9 | 99.91% |

Every field kept the same nonspace string in all three readings. A physically admissible placement attains the unrestricted minimum on every field. There were 13,022 edits before repair. Fixing spacing could remove at most 11,592. The learned layer removed 11,558 (99.71%), leaving only 34 above the best feasible total of 1,430. This is a ceiling on repairing this particular transcription by changing its spaces. It does not bound the accuracy of a question-answering model.

### Previously evaluated printings

We preserved the original study. Replaying all 1,536 original fields recovers their earlier camera decisions. These are retrospective transcription errors with the three policies. The final two columns measure edit distance after erasing spaces on both sides. We did not use the old questions to reselect a threshold.

| Language | Original | Threshold | Learned | Original letters | Learned letters |
| --- | ---: | ---: | ---: | ---: | ---: |
| German | 655 | 461 | 313 | 293 | 293 |
| Spanish | 1448 | 623 | 419 | 412 | 412 |
| Vietnamese | 10980 | 903 | 740 | 728 | 728 |

## Verification and cost

All 3,456 requested answers are accounted for. The checks recovered 2,193 nonempty replies and their original citations, covering 43,593 output marks. These include 15 capped replies. Another 1,263 stopped without an answer. There were 180 replies with more than one matching position. The independent implementation verified the character totals, answer decisions and 39 paired intervals. It found maximum drift 1.78e-15. The additional spacing diagnostic uses the checked readings after scoring. The kernel check covers 13 results. Separate tests compared 3,480 constrained chains to brute force and lifted 1,815 alignments without changing the cost.

| Stage | Wall s | CPU s | Host GiB | GPU GiB | Board kWh |
| --- | ---: | ---: | ---: | ---: | ---: |
| [population](population.json) | 66.1 | 65.7 | 2.00 | — | — |
| [print](print.json) | 61.6 | 61.5 | 0.58 | — | — |
| [fit](fit.json) | 401.3 | 401.0 | 0.88 | — | — |
| [capture](capture.json) | 1142.0 | 1141.3 | 1.14 | — | — |
| [replies](replies.json) | 357.9 | 337.6 | 6.74 | 10.19 | 0.0158 |
| [reopen](reopen.json) | 245.2 | 244.8 | 1.79 | — | — |
| [result](result.json) | 14.7 | 14.6 | 1.39 | — | — |
| [check](check.json) | 4.0 | 4.0 | 0.40 | — | — |
| [limits](limits.json) | 17.2 | 17.1 | 0.64 | — | — |

One CPU core, no swap and one RTX 4090 D for the shared 4B answer writer. Board energy covers the complete measured GPU interval. The capture stage includes both the old and the new sample. Generation, archival and verification have separate costs. All private questions, images, individual answers and weights remain local.

All three [planned decisions](check.json) passed, including the check against different passages. Include the learned spacing layer as an additional choice in the workstation reader and retain the original camera. The larger unmet need on these pictures is to use the available words correctly.
