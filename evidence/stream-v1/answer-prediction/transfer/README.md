# Do the visual predictions help outside encyclopedias?

The gain on [three development panels](../) did not carry over to unfamiliar news and reviews. On whole rendered pages the ordinary reader answered 107 of 512 questions, against 88 for the reader trained to predict the appearance of the answer. The latter's deficit was 3.71 percentage points (95% interval 0.98 to 6.45). With every character already separated, the two readers answered 105 and 101 questions, a difference of 0.78 points (interval −1.95 to 3.52).

We selected 64 documents from each of four [collections](protocol.md) before measuring either condition. Each contributed two distinct questions with disjoint answer locations. The English sources were the New York Times and Amazon portions of [SQuADShifts](https://proceedings.mlr.press/v119/miller20a.html). Chinese sources were news and reviews from [M2QA](https://github.com/UKPLab/m2qa). The questions came from the source authors. Answer selection had access only to glyphs and their positions.

| Reader | Separated / 512 | Whole page / 512 | Including gaps / 512 | Both on one page / 256 | Question erased / 512 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pages | 151 | 140 | 126 | 31 | 4 |
| More | 108 | 99 | 90 | 13 | 14 |
| Direct | 105 | 107 | 89 | 20 | 16 |
| Displaced | 96 | 93 | 76 | 17 | 20 |
| Predict | 101 | 88 | 73 | 12 | 11 |

For separated glyphs, every source position must agree with an accepted occurrence. On uncut pages we require exactly its nonspace positions. The third numeric column also requires spaces. The pair and erasure counts concern uncut pages. The [position check](coordinates.json) covered all 10,240 outputs including the erased controls. Intervals use 10,000 paired document resamples per collection. The four collections have equal weight.

## Two obstacles to transfer

* With exact cuts, Predict found 86 of 256 English answers and 15 of 256 Chinese ones. Even the larger Pages model found only 21 of the Chinese answers. A better camera alone cannot resolve this gap.
* The camera changed what the reader could use. Predict succeeded on 83 questions in both forms, 18 with cuts alone and five from the uncut page alone. Erasing the question reduced its whole-page score by 15.04 points (interval 11.91 to 18.16). Sensitivity to the question did not establish reliable comprehension.

The shared camera took 8.69 seconds on all 256 page images. With one scan for the two questions on each page, the measured camera and selection stages together took 11.95 seconds for Predict, 12.20 for Direct and 18.03 for Pages on the RTX 4090 D. These totals exclude spelling the selected ink. The inputs were rendered from original passages. Natural photographs and arbitrary layouts could add further errors.

[Source selection](sources.json) · [Responses and file checksums](freeze.json) · [Results by domain](result.json)

The original material, page images and individual responses are held privately. The authors of the training and evaluation collections retain their respective rights. This evaluation makes no use of the reserved DRCD test pool.
