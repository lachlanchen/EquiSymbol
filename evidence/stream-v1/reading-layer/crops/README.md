# Adapting a character reader to cuts from continuous printed lines

A clean image of an isolated letter leaves white space on both sides. A cut from a word can include the tail of a neighbour, an unbalanced margin or a blank strip that is narrower than a printed letter. On 289 previously examined documents in two impressions, our [compact optical reader](../) made 29,734 edits in 247,356 characters. The [line camera](../../flow/) made 1,140 on the same pages. We tested how much of this gap could be closed by changing the **training images**.

## Training on neighbouring ink

We prepared [89,016 printed lines](print.json) from 13 collections. We varied the font, size, placement, print quality and cut position. The generator retained 3,426,692 character positions including 390,314 spaces. We separately verified the rendering of sampled source material and prepared [192 more development documents](transfer.json) without looking at predictions. These additional passages came from 12 of the collections. Each has a clean and a degraded rendering. They are synthetic impressions of real text. Their scores do not establish performance on phone photos, handwriting or arbitrary page layouts.

We continued the [four-table character model](../geometry.md) with the 908,352-weight image encoder fixed. Each fit used six passes over the new training subset, mixed with original separate-letter exposures. Both used 7,986 updates, 19,655,310 new and 25,158,095 rehearsal positions, on one RTX 4090 D. The [first](cuts-fit.json) kept all 1,371,076 parameters of the contextual reader and used 127.7 s. The [second](tone-fit.json) added a projection of twelve photometric measurements with 2,304 weights and used 131.4 s. These sizes exclude the encoder, reference directions, camera layout model and language model. We kept each final state. The loss used character identities. Rehearsal included the text of earlier training questions and answers without a question-answer loss.

## Error counts

Characters count insertions, deletions and substitutions. A perfect impression has no edits after the shared line break model. The paired analysis samples underlying documents with both impressions together. The earlier questions and earlier separate-letter evaluation are repeated diagnostic panels.

| Reading | Additional edits / 164,720 | Perfect impressions / 384 | Earlier edits / 247,356 | Separate characters correct / 1,738,284 | Complete separate pieces / 15,554 |
|---|---:|---:|---:|---:|---:|
| Line camera | 1,173 | 185 | 1,140 | — | — |
| Original character reader | 22,595 | 0 | 29,734 | 1,732,089 | 12,038 |
| Adapted reader | 1,106 | 99 | 1,408 | 1,734,561 | 13,938 |
| With photometric inputs | 1,085 | 111 | 1,290 | 1,726,691 | 12,198 |

The same-size adaptation eliminated 95.1% of the original edits on the additional documents. Mean within-document error fell by 13.08 percentage points (paired 95% interval 12.37 to 13.81). All 192 documents improved. The larger variant had 21 fewer edits, with an interval on its advantage over the smaller fit of −0.019 to +0.029 percentage points. The line recognizer still produced many more perfect pages. Against the line recognizer, the adapted model won on 30 documents and lost on 124, with the interval for mean savings spanning zero. A few large gains can coexist with many small losses.

## Sending the readings to the language model

The same 79.52M assistant answered two questions per article from the estimated spelling. The language model weights, question and greedy stopping rule stayed fixed. Numbers in parentheses count articles where both replies were exact. There are 96 English and 76 Chinese articles.

| Reading | Clean EN / 192 | Damaged EN / 192 | Clean ZH / 152 | Damaged ZH / 152 |
|---|---:|---:|---:|---:|
| Line camera | 89 (19) | 91 (21) | 35 (5) | 34 (5) |
| Original character reader | 62 (8) | 13 (0) | 29 (2) | 22 (2) |
| Adapted reader | 89 (17) | 88 (20) | 35 (5) | 34 (5) |
| With photometric inputs | 89 (18) | 89 (20) | 34 (5) | 34 (5) |

The fixed [selection rule](design.md) admits the smaller adaptation for individual glyphs. The camera remains the default for continuous text. The [public reader](../../../../models/glyph-stream/reading/cuts/) also exposes the adapted channel for pages and can preserve uncertain glyphs without accepting a spelling. Its zero-threshold option reproduces the experimental decoding policy. The production threshold can leave positions undecided and has different semantics.

[Original emissions](freeze.json) · [Scores and intervals](result.json) · [Independent recount](verification.json) · [Fitting code](../../../../research/train_stream_crop_learning.py)
