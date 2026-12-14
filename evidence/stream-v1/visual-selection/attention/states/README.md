# Does anticipating the first word help a model point to an answer?

An estimate of the first token changes which pictures a model selects. The trained selector can rely on that estimate even when another selector learns to find answers just as well without it. This distinction matters for a system that can answer with marks it cannot name.

We kept our bilingual language model frozen and taught three selectors to locate the correct sequence of glyph images. Each received the same language attention and observations of the original page. We added residual states from two internal layers, the estimated probabilities of starting a reply with parts of the page, or both. The [measurement note](measurement.md) describes the byte alignment, probability sums and a limitation on repeated names. The [training and assessment plan](design.md) fixes the comparisons and resource limits.

## All 513 mixed-print articles

The primary test used both answers for every article. The combined reader went from **48 to 46** fully answered English articles (21 gains and 23 losses) and **24 to 11** Chinese (4 gains and 17 losses) against the attention-only native baseline. The paired changes were −1.06 percentage points (95% article bootstrap interval −7.98 to +5.85) and −4.00 (−6.77 to −1.54). The test failed in both languages. No live switch was made.

| Inputs | English exact /376 | Both /188 | Chinese exact /650 | Both /325 |
|---|---:|---:|---:|---:|
| Visual control | 138 | 25 | 43 | 1 |
| Native attention | 196 | 48 | 146 | 24 |
| Attention and contextual states | 201 | 50 | 132 | 18 |
| Attention and first-token estimates | 192 | 47 | 118 | 18 |
| All three | 191 | 46 | 133 | 11 |
| Trained with all, context removed | 185 | 45 | 100 | 13 |
| Trained with all, first-token estimates removed | 115 | 20 | 59 | 3 |
| Qwen attention | 243 | 79 | 150 | 21 |

Among individual answers the combined reader gained 38 and lost 43 English hits. It gained 44 and lost 57 in Chinese. Mean intersection over union with an accepted span changed from 0.669 to 0.663 in English and 0.421 to 0.397 in Chinese. Of the 191 and 133 correct intervals, 178 and 113 contained noncanonical pictures. Estimated spellings were correct on 177 and 120 questions.

## The original primary subset

Each entry gives **exact quotations / articles with both questions correct**. This subset has 96 English and 76 Chinese articles with two questions each. The passages and questions had already been used in earlier evaluations. A quotation had to reproduce the accepted interval of source pictures. We report recognition of the words separately.

| Observations available to the selector | English, 192 / 96 | Chinese, 152 / 76 |
|---|---:|---:|
| Visual control | 65 / 12 | 14 / 1 |
| Native attention | 100 / 24 | 30 / 4 |
| Attention and contextual states | 100 / 25 | 35 / 4 |
| Attention and first-token estimates | 96 / 23 | 23 / 2 |
| All three | 93 / 21 | 30 / 1 |
| All three trained, context removed at inference | 92 / 22 | 27 / 4 |
| All three trained, first-token estimates removed at inference | 54 / 6 | 13 / 0 |
| Qwen attention, separate larger model | 120 / 38 | 31 / 3 |

Adding both signals to the native selector lost 3.12 percentage points of two-question accuracy in English (95% article bootstrap interval −12.50 to +6.25) and 3.95 in Chinese (−9.21 to 0). The Chinese count of 30 correct answers conceals 12 gains and 12 losses on individual questions. Only one of the four original two-answer successes survived. Across the two languages 89 and 25 of the combined reader's correct replies included noncanonical images. Only 86 and 26 of its estimated spellings matched accepted answers.

Removing the first-token estimate from that trained model lost 39 English and 17 Chinese quotations. The model had adapted to a signal that did not improve the matched training comparison. Context alone gave five extra Chinese answers on this subset (change +3.29 percentage points, interval −2.63 to +9.21). Pooling in the 249 previously used Chinese articles reversed that difference, to 132 versus 146 out of 650. The [original native attention selector](../) stays available in the reading room.

## Cost and scope

Each fit used the same 67,442 questions and 433,430 presentations over 13,575 optimizer steps. Recording 288 extra values per position required 12,771,919,008 bytes for 44,346,941 positions and 342 s. All earlier attention bytes matched. On one RTX 4090 D the [context](fit-context.json), [first-token](fit-symbol.json) and [combined](fit-combined.json) runs took 298, 282 and 274 s including preparation, each peaking at 13.23 GiB allocated. The evaluation pass took 136 s. Timings exclude the original training of the shared models.

The three new selectors use 976,930, 948,258 and 981,026 active parameters against 944,162 for the attention control. Each stores 981,026 parameters in a 3,930,696-byte checkpoint. With the [reader and its reference directions](../../../reading-layer/) plus our 79,524,480-parameter language model, the combined path needs 87,244,454 scalar values. This tally excludes the optional larger partner, page segmentation and other studio tools.

The [release](freeze.json) binds every output before joining to accepted answers. The [independent recount](verification.json) checked 498,364,350 legal interval scores, 15,390 returned packets and 246,638 original cells, including 106,407 without a canonical address. It reproduced all 360 interval estimates. [Full measurements](result.json) and [question-level comparisons](questions.jsonl.gz) cover plain, mixed and printed views, including the previously used panels. Exposure to source texts during pretraining remains possible.
