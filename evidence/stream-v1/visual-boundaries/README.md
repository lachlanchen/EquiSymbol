# From an available cut to the right sign

[Source design](protocol.md) · [Line construction](training.md) · [Boundary probabilities](theory.md) · [Model](fit.json) · [Frozen replies](freeze.json) · [Page scores](result.json)

The new camera made a correct cut available on **1,023 of 1,024** requests in four-sign paragraphs. The four-block reader returned **652** of those signs exactly. Only 75 of 256 paragraph and typeface combinations passed all four questions. The reader missed the prescribed majority on every language and typeface. The production decision remains unchanged.

## Testing the whole return

The [additional set](sources.json) uses 64 English and 64 Chinese paragraphs with two answer signs and two distractors. Two questions on each passage refer to different answers. We also exchange the answer signs on the page and repeat both questions. Each instance uses the original raster and keeps the returned source pixels. Matching a spelling or pointing roughly to the right place earns no exact credit. The [earlier set](../inline-reading/) has only the two answer signs. The documents and questions had been evaluated in other conditions. The four-sign arrangement was new. Both arrangements are constructed and cannot establish knowledge of historical meanings.

Each arrow compares the same [Contract language weights](../mark-transport/) with the original cuts and the learned camera using pooled boundary probabilities. The first three scores use 256 individual requests. Erased removes the content of the question but keeps the new camera. Four requires every answer and swap on one paragraph, out of 64. Intervals give the paired difference in Four, in percentage points, over 10,000 resamples of paragraphs.

| Signs | Language | Type | Cut available | Exact | Erased | Four | 95% interval |
|---|---|---|---:|---:|---:|---:|---:|
| Four | English | sans | 74 → 256 | 49 → 156 | 109 | 2 → 16 | 12.5 to 32.8 |
| Four | English | serif | 88 → 256 | 57 → 174 | 108 | 4 → 22 | 17.2 to 39.1 |
| Four | Chinese | sans | 175 → 255 | 108 → 163 | 83 | 6 → 20 | 10.9 to 32.8 |
| Four | Chinese | serif | 174 → 256 | 90 → 159 | 84 | 3 → 17 | 12.5 to 32.8 |
| Two | English | sans | 37 → 256 | 28 → 190 | 120 | 0 → 23 | 25.0 to 48.4 |
| Two | English | serif | 57 → 256 | 43 → 206 | 127 | 0 → 33 | 39.1 to 64.1 |
| Two | Chinese | sans | 200 → 256 | 125 → 171 | 115 | 5 → 19 | 10.9 to 32.8 |
| Two | Chinese | serif | 184 → 256 | 108 → 167 | 117 | 4 → 20 | 14.1 to 35.9 |

On four-sign pages, erasing the question left 384/1,024 individual matches but zero complete groups. Of the 372 failed individual returns with the question intact, 193 fell on the partner and 81 on a distractor. A correct cut was available in 255 of 256 groups. Location alone, before requiring exact pixels, rose from 603 to 652. Much of the improvement in exact quotation came from a better cut at a location the reader could already find.

Choosing a single boundary mode gave the same reported availability and exact totals as summing over equivalent cuts in all eight conditions. The gain belongs to training the optical layer. This comparison gives no measurable advantage to pooling. The switch also passed the ordinary-page retention test, with no change in equal-collection mean location or spelling on 385 sans pages and a loss of 0.084 points on serif. It does not fix earlier losses relative to the student before the mark-transport training.

## Cost and scope

The detector adds 406,339 entries for 17,376,543 total and 76,645,477 bytes of combined model assets. The 16,384 updates on one RTX 4090 D took 254.6 s and used 2.20 GiB peak allocated device memory. The cumulative board counter increased by 55.79 kJ. On 4,096 ordinary calibration lines the selected threshold returned one peak. On the separate calibration lines with drawings it located a center within two pixels for 10,240 of 10,240 placements. The median timed request on the additional pages rose from 16.29 to 22.60 ms. These timings use the complete comparison path, distinct from the [focused reader](../evidence-geometry/) measured on plain text.

Learning where one picture ends removed most optical failures. The remaining task is to associate a question with the role a sign plays in the sentence, including cases where it is only a distractor.
