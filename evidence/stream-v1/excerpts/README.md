# Can you ask for the meaning and the history separately?

[Rules](learning.md) · [New evaluation](selection.md) · [Both sets of predictions](freeze.json) · [Results](result.json) · [Independent verification](recount.json)

The reader looked up 320 illustrated headwords. We asked two questions in English and the same two in Chinese. Both requested the headword, pronunciation, and original forms in time order. One asked for the definition from Unihan. The other asked for the opening of the account of the written form in English Wiktionary. Including both quotations in one answer lost credit. We checked the wording and reference number, natural stop, and every original image in order. The model had to generate its own search key.

| Questions answered completely | Earlier writer | After training |
|---|---:|---:|
| English, meaning | 72 / 320 | 217 / 320 |
| English, history | 5 / 320 | 167 / 320 |
| Both English requests | 0 / 320 | 108 / 320 |
| Chinese, meaning | 110 / 320 | 138 / 320 |
| Chinese, history | 7 / 320 | 191 / 320 |
| Both Chinese requests | 0 / 320 | 99 / 320 |
| All four | 0 / 320 | 38 / 320 |

The paired gains for both answers were 33.8 percentage points in English (95% interval 28.4 to 39.1) and 30.9 in Chinese (25.9 to 36.3). Each resample kept all questions about one headword together. Overall, full credit rose from 194 to 713 of 1,280. The two systems returned both requested quotations together on 446 and 69 requests, respectively. The updated model more often committed to just the requested source.

## Where the model still fails

On 198 requests the updated reader did not reach the right page. On the other 1,082, the writer produced the requested citation on its own, with valid text and a natural stop, 733 times. Requiring the head and pronunciation left 719. Checking the pictures left 713. A definition in the right book can still be followed by the wrong citation. [Exact scoring code](../../../research/grade_stream_excerpts.py)

| Correct paired replies after training | English | Chinese |
|---|---:|---:|
| Model looks up the article | 108 / 320 | 99 / 320 |
| Supply the right article | 122 / 320 | 127 / 320 |
| Supply it with its caption and drawing pairs in reverse order | 112 / 320 | 123 / 320 |
| Substitute an unrelated article | 0 / 320 | 0 / 320 |

With unrelated pages even the single complete answers fell to zero. Exposure matters. Of the 320 families excluded from the update, 239 occurred in an earlier editorial fit. In the remaining 81 families, the two English questions succeeded together on 34, the Chinese on 38. The backbone or visual banks may previously have seen their forms. The [selection record](panel.json) includes 160 shortened accounts. The writer met both English requests on 35 of these versus 73 of the 160 complete accounts. In Chinese the corresponding counts were 22 and 77. An opening can omit qualifications that come later.

## What changed elsewhere

The [development dictionary and earlier test questions](controls.json) ask for two different values, with no extra material. The updated writer returned both on 88 of 128 development entries and 57 of 64 earlier test entries after lookup. The earlier illustrated writer returned neither pair in full on any entry. The two sets use different questions from the illustrated comparison. Other specialist readers have also seen the earlier benchmark.

On the older [picture-order questions](../glyph-dialogue/), with the right page supplied, the score fell from 950 to 757 of 1,024. Asking for a pair of periods in both orders reduced complete English pairs from 249 to 145 of 256 and Chinese pairs from 199 to 170. This regression and the low absolute rates on the two new requests rule out replacing the original reader under the registered criteria. A choice of reader changes the trained weights. The interface does not examine the question to select between them.

## Training and cost

We continued the [pointer writer](../illustrated/) on the frozen [79.52M backbone](../assistant/). Its 1,357,698 trainable parameters control reading, selection and copying from the visible page. The [training inventory](training.json) covers 337,813 articles in 266,061 families. Sources include the English word histories, affix and root books, Hanziyuan, oracle inscriptions, Shuowen, the word graph, Wiktionary and Unihan. Each example uses a field or pictures that are present in the indexed article. Excluded families and unusable records remain excluded. The [training pairs](../../../research/stream_excerpt_exercises.py) use programmatically constructed targets. At inference, a language model writes a query, receives an indexed page and writes a response one action at a time. No other language model participated.

Of 666,711 teaching requests, 584,941 were for individual fields. Each request trained a title and an answer. [Independent reconstruction](training-replay.json) checks the schedule. A completed pass contains 129,451,689 unpadded positions, 140,729,144 padded positions and 14,730,201 supervised actions.

The [first attempt](first-attempt.json) failed a padding assertion before saving. After [checking the actual allocation](padding.md) we repeated the full schedule. We charge [83,340 steps and 3,302.835 seconds](two-attempts.json) on one RTX 4090 D, including the failed run. The [released state](fit.json) uses the last 41,670 steps, occupies 5,438,376 bytes in addition to the backbone, vision and library assets, and reached 4.10 GB allocated GPU memory. The same seed and example order did not produce identical losses. Among 165 logged running means, 163 differed, with a maximum absolute difference of 0.001496.

The [first](emit-prior.json) and [second](emit-continued.json) evaluation runs took 637 and 665 seconds. We verified all 5,376 title calls, 11,264 distinct physical answer calls and 21,005 image occurrences before reading the scoring keys. Identical inputs shared a call within a release. The [second scorer](../../../research/stream_excerpt_replay.py) checked 15,872 logical responses, 1,252 paired counts and 52 intervals. The study measures exact correspondence with the displayed edition. Historical reliability and free explanation require separate checks.

## What a browser download contains

We opened the first four prompts and the first successful multiple-picture request from the updated GPU run. This selection includes the first failure. Each question went through both CPU writers with the standard decoder and again with the visible path enabled. The [browser log](browser.json) compares the user files directly to the batch run. Its picture counts and correctness flags are from that earlier run. The [download check](download.json) recounts what actually reached the screen.

| Reader setting | Requests | Downloads | Same packet as GPU | Same after reversing the outline display |
|---|---:|---:|---:|---:|
| Standard | 10 | 10 | 7 | 9 |
| Visible path | 10 | 5 | 2 | 4 |

In five cases the visible path reported that the predicted title had no article. The original offline run also lacked those articles. A standard response with no article cannot earn credit here. In each mode one delivered multi-picture answer differed from the GPU answer even after reversing all unambiguous letter outlines. We have kept that difference. An earlier correct GPU response is no guarantee of an identical interactive response.

Every downloaded stream survived inversion and redisplay. The five pre-decoding sheets held 876 visible tiles. Joining consecutive byte fragments between photographs gave the same 832 cells as the five canonical answers. At the first alternative picture in the multi-picture answer, a change at step 13 produced a different reply. The interface rejected a stale prefix and undo restored the original file byte for byte. See the [browser exercise](../../../research/check_stream_excerpt_browser.py) and [independent readback](../../../research/check_stream_excerpt_returns.py).
