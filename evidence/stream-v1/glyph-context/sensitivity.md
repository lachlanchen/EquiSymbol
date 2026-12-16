# Repeated marks respond to context, but which context?

Every occurrence of one printed character in a question or passage starts with the same picture. We subtracted the mean of the features for that picture within that field. What remains varies among occurrences. The two sets of features came from the visual and language layers of the same pretrained system. Both serve as training targets. No question-answering model was run during this comparison.

## The two measurements agree on a new passage

On 43,635,857 repeated positions we fitted 32 linear projections by [regularized canonical correlation](methods.md). A tenth of the training passages had been excluded from the projection fit. The 4,851,320 repeated positions on those passages gave mean correlation **0.2310** across the 32 paired projections, close to the fitting value 0.2306. Individual results ranged from 0.1086 to 0.6188. Rotating the language vectors among occurrences of each picture reduced the mean to −0.0355. A rotation need not have expectation zero. For a pair of centered occurrences, for example, it negates both vectors.

[Visual extraction](vision.json) used 53,646,087 glyph positions in 87,966 original requests, including nonrepeated positions. In 7,223 groups the visual pass took 446.75 seconds on one RTX 4090 D. All 26 comparisons at the two measured depths matched the unmodified singleton teacher exactly after the [arithmetic correction](precision.md). The visual sketch clipped 669 of 3,433,349,568 coordinates. [Estimating and applying the projections](agreement.json) took another 32.61 seconds. These times exclude the [earlier language feature extraction](../pooled-reader/teacher.json).

## The same observation does not establish question sensitivity

We then held every passage glyph and its physical location fixed. The two questions had to differ in ink while using the same number of glyphs. In the primary comparison all language-piece addresses at passage marks had to stay fixed as well. For each pair of questions we compared the change in the visual projection with the change in the language projection at exactly the same passage sites.

| Positions fixed | Passages | Positive / negative | Mean cosine of changes, 95% interval |
| --- | ---: | ---: | ---: |
| Pictures and language pieces | 29 | 17 / 12 | 0.00243 [−0.00340, 0.00876] |
| Pictures only, language addresses changed | 139 | 74 / 65 | 0.00155 [−0.00101, 0.00410] |
| Together | 168 | 91 / 77 | 0.00170 [−0.00069, 0.00414] |

The [registered minimum](same-page.md) was 32 primary passages. Only eight CMRC and 21 DRCD training passages qualified. None came from SQuAD. The primary sign balance interval ran from −0.172 to 0.517, and neither endpoint test established positive association. Ratios of squared change to summed energy across both questions were 0.0110 in vision and 0.0353 in language. All differences were nonzero. Across the 168 Chinese passages, the largest absolute discrepancy between the crossed assignment margin and the inner product of differences was below $3\times10^{-12}$.

Of 6,665 passages in the excluded portion of training, 5,823 had only one request and 674 more lacked two distinct questions of equal glyph count. These measurements describe the excluded subset of a training corpus. We do not infer that language meaning is absent. They show why high correlation across occurrences is insufficient to support claims about **which answer a question requests**. The [paired reading objective](../reading-transfer/training.md) addresses that distinction directly, with article-level comparisons on the answers themselves.

[Measurements and intervals](same-page.json) · [Independent calculation from the recorded features](../../../research/glyph_context/same_page.py) · [Tests with fixed and exchanged vectors](../../../tests/test_context_same_page.py)
