# Reading an entire low-resolution form

The earlier book check covers selected positions in a page. Here every word from the form annotations contributes to the denominator. All three systems received the unedited full PNGs of the 149 **training** forms from [FUNSD](https://guillaumejaume.github.io/FUNSD/). The original test split remains separate. The [scorer](../../../research/stream_forms.py) loads the annotations only after saving every response. Page identities, counts and timings are public. The response text and images stay local.

| Observation | Mean word F1 | Spatial recall | Mean F1 with another page | Median seconds |
|---|---:|---:|---:|---:|
| [Original](training-camera.json) | 28.0% | 26.2% | 7.0% | 1.34 |
| [Native patches at the size of the print](training-local.json) | 35.9% | 34.0% | 8.8% | 1.58 |
| [Remove printed rules first](training-ruled.json) | 46.2% | 45.3% | 10.0% | 1.61 |

The [input layer](../../../radial/glyph_form.py) estimates character size from connected components. It suppresses long thin lines before observing patches around the remaining ink. The learned compass and line weights stay fixed. The original reader reported vertical writing on 68 forms and a quarter turn on 18. Local patches yielded zero of each. After rule removal the counts were one and zero.

For each page, the [word comparison](../forms-plan.md) counts each occurrence once and ignores case, punctuation and order. Spatial recall further requires intersection with the annotated word. A separate order check found 24,087 of 24,154 unambiguously localized word pairs in the right order within a field. This is conditional on successful recognition and matching. It gives no measure of how entire tables or fields are read.

The [decision](decision.json) selects suppression followed by local observation. Mean F1 rose by 18.27 points against the original path, with a paired page interval of 15.48 to 21.18 points. The first improved form, 0000971160, went from one to 45 matches among 140 printed words. On the first loss, 0001463448, the count fell from 15 to 14 among 95. All 149 diagnostic forms met the size conditions. One of 728 control lines also qualified, remaining incorrect on every path. The 156 original book pages and 180 layout images followed their previous routes.

A majority of word occurrences still failed. The first page shows ordinary Latin letters confused with less frequent symbols, split lines and extra marks. More work on recognition and the positioning of small print is warranted. These development comparisons and the [predeclared criteria](../forms-recovery-plan.md) support selection within this experiment only.

## Recognizing the small print

Increasing [layout resolution](detail-choice.json) improved mean F1 across these sheets from 46.2% to 49.7%. Knowing where a word begins still leaves a transcription problem. In a [diagnostic](words.json) with the annotated word boxes supplied, the standard reader recovered 12,293 out of 22,090 words. A restriction to printable Latin symbols raised that count to 12,815.

A [small recurrent layer](../../../radial/glyph_stencil.py) now reads two levels of the existing convolution. It proposes a transcription of a whole line and can defer to the multilingual classifier. We reserved the [30 pages with smallest image hashes](internal.json) before fitting it. The [feature set](features.json) combines 119 forms with reduced-size print from the existing training collection. The [fit](stencil.json) used 228,898 additional parameters, 65,566 examples per pass, 12 passes and 12,187 updates in 2,713 seconds on one CPU core.

| Automatically observed development pages | Previous F1 | Recurrent F1 | Previous spatial recall | Recurrent spatial recall |
|---|---:|---:|---:|---:|
| 119 used for fitting | 49.4% | 64.6% | 51.1% | 66.3% |
| 30 reserved for validation | 50.9% | 66.1% | 52.4% | 67.1% |

All 30 validation forms improved in [paired comparison](stencil-choice.json). The mean F1 gain was 15.2 percentage points with a 95% page interval of 12.9 to 17.6. On the first of these forms, 0000989556, the model recovered 161 of 237 words, up from 102. Median inference time for these 30 was 2.19 seconds per page. One of the 728 earlier line images met the small-print conditions and remained incorrect. No original book or typeset page changed routes. The [selection rule](../readout-plan.md) retains the additional readout. Earlier geometry decisions used all 149 forms. An independent transfer comparison requires the separate 50 test forms.

## When two readings nearly tie

A [prefix decoder](../../../radial/glyph_prefix.py) keeps eight candidate strings, combines retained alignments of each, and records placements along the strongest retained path. An optional [531,441-byte table](letter-prior.json) scores the next Latin letter or word boundary from the previous three letters. It saw 22,229,813 letters from the training windows of English Wikipedia. It stores no word list. The table cannot recover characters excluded by the visual search.

| Path through the same frozen features | Mean F1 | Mean spatial recall | Median seconds |
|---|---:|---:|---:|
| Best symbol at each frame | 66.09% | 67.15% | 2.95 |
| Eight candidate strings | 66.21% | 67.35% | 2.84 |
| Eight candidates and a letter prior | 68.01% | 69.20% | 3.06 |

On the same 30 validation images, the [paired change](prefix.json) with the table was +1.91 points against the frame decoder (95% interval +1.37 to +2.48) and +1.79 points against search alone (+1.27 to +2.33). The table improved 25 images and tied five. These are development comparisons under the [registered rule](../spelling-plan.md). Timings are from a separate interleaved run of the three decoders. No line or book control changed text. A replay initially stopped on a confidence difference. New and original code in the same process agreed on that image. On the full replay all earlier greedy texts, boxes, frame intervals, IDs and grades agreed, with a maximum confidence difference of 0.0000018 across processes. [Alignment tests](../../../tests/test_glyph_prefix.py) enumerate small examples, including a repeated letter and a reversal of the frame-wise prediction.
