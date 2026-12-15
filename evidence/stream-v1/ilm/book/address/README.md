# Finding a headword and its date on a complete printed page

On 33 unseen pages of John Ayto’s *Word Origins*, the reader with fixed length coordinates located both printed regions in **291 of 292** requests. It refused both positions for all 292 absent keys. Changing only the question typeface reduced the number of joint hits to **93**. The form of a word matters even when every required region is within reach.

[Reader and checkpoints](../../../../../models/glyph-stream/address/) · [Study design](protocol.md) · [Source enrollment](sources.md) · [Visual training](training.md) · [Evaluation](evaluation.md) · [Full results](result.json)

## The task

Each input is an unmarked scan 1,600 pixels wide and an independently printed question in the form of a headword. A fixed page filter cuts the image into ordered regions. The reader scores all legal intervals of one to 32 regions on a line for each of the two roles. It can choose absence separately for either. A returned address recovers an exact sequence of original image crops, even when none has a text label. No decoded characters or candidate list enter the learned score.

The 484 training pages contain 4,188 enrolled headings. The 32 development and 33 test pages have 281 and 292. Each positive has an absent-key control drawn from another page, choosing the closest available length on the first eligible page. Lengths can differ. A missing heading can occur in running text. The camera was developed on this edition. These are new pages for learning the relation within that layout.

An answer succeeds when both rectangles cover the vertical midpoints of the printed targets, overlap their horizontal extents at intersection over union of at least one half and reach the same threshold on area. A correct rejection needs two abstentions. These tests measure localization. They do not require a reading of the date or an explanation of the word’s origins.

## Results

Each entry gives **joint hits / correct rejections**, with the column denominator applying to each count separately. Changing to DejaVu Serif affects only the pictured key. The OCR comparator receives the original spelling and applies the same bracket rule in both columns. It has this privileged information throughout.

| Method | Dev ordinary, 281 | Test ordinary, 292 | Dev serif, 281 | Test serif, 292 |
|---|---:|---:|---:|---:|
| Predict | 280 / 281 | 289 / 292 | 43 / 281 | 36 / 291 |
| Fixed | 280 / 281 | 291 / 292 | 91 / 281 | 93 / 289 |
| Learned | 280 / 281 | 290 / 292 | 85 / 281 | 95 / 292 |
| Predict with key suppressed | 0 / 281 | 0 / 292 | 0 / 281 | 0 / 292 |
| Raw silhouette | 210 / 281 | 213 / 292 | 0 / 269 | 0 / 278 |
| Tesseract with spelling and layout rule | 281 / 281 | 291 / 292 | 281 / 281 | 291 / 292 |

All 573 positive requests had at least one reachable pair. The stricter check that all printed character centres fell inside the two sets of returned crops credited Predict on 254 and 267 ordinary requests and 37 and 35 serif requests. For Fixed these counts were 247 and 262, then 82 and 88. A good bounding rectangle can hide a missed character. On test, Predict returned both parts 290 times in ordinary print and just 42 times in serif. Most serif failures were already present at the decision to return two intervals.

## What the comparisons establish

**Question identity.** Erasing the question while retaining length erased every joint Predict success. Could a different length-only system do better? Even granting access to the reference positions, a deterministic answer per page and question length can attain at most 85 of 281 development hits and 81 of 292 test hits while keeping false acceptance at or below 10%. The [finite ceiling](length.md) uses exact set intersections and an integer budget. On changes between two real requests with the same page and key length, ordinary Predict changed its selection on 54 of 54 and 51 of 51 directed comparisons. Both answers were right in 53 and 51. These comparisons share pages and some questions. They are not independent trials.

**Prediction.** Letting the auxiliary representation loss update the reader failed the [predeclared rule](protocol.md). On ordinary keys, the equal-page joint difference Predict minus Fixed was 0 percentage points on development and −0.55 on test, with 95% paired intervals [0, 0] and [−1.65, 0]. On serif keys it was −16.99 [−25.89, −8.64] and −20.02 [−28.20, −12.15]. These intervals resample complete pages, 10,000 draws. The experiment used one initialization and one edition. The design does not support extrapolation to other training seeds.

**Equal coordinates.** Fixed met the descriptive two-point tolerance against Learned on both positive localization and correct rejection, using both request and page weighting. This is a point-estimate rule. Test serif, for instance, had a page-weighted joint difference of +0.24 points with interval [−5.38, +5.69]. The 130,530 trainable reader parameters save 2,048 against learning the extra basis. Folding a fixed orthogonal basis into the preceding linear map gives the same minimal parameter count. A full photograph also needs the 34,276-parameter camera.

**Deployment.** The automatic-use criterion failed on serif questions in both splits. Keep this as a relation-specific experiment. The practical next checks concern the appearance of the query and transfer to a new page layout. The two changes can fail separately.

## Resources and audit

Training used 24 passes over 4,188 positive and 4,188 negative requests per pass. Each run completed 29,664 updates. The recorded training times on RTX 4090 D were 815.0 s for [Fixed](fits/fixed.json), 758.3 s for [Learned](fits/learned.json) and 987.5 s for [Predict](fits/predict.json). Peak allocation per model was at most 1,944,086,528 bytes. The times describe the actual runs, including separate-device scheduling. No paired speed claim follows from them.

The [CPU release](freeze.json) measured the 65 pages once in 52.85 s after rasterization and took 69.63 s for the batched Predict scores for 2,292 requests. The separate installed Tesseract pass took 142.75 s for 65 pages and used 0.19 s of subsequent rule-based lookup. Predictions benefit from different kinds of reuse. The [independent recount](recount.json) matched 128,352 checks and 160 intervals, with maximum absolute discrepancy 1.12 × 10⁻¹⁶ or less. The [public counts](pagecounts.jsonl.gz) preserve the split and page structure. Original book pages and item answers stay private.

### Numerical reproducibility

The [first audit](first-normalization.json) failed its absolute 0.0001 tolerance comparing the saved float32 probabilities with float64 normalization. One of 27,504 laws crossed the limit. It belonged to Fixed, with an absolute difference of 0.000135784. The selection uses the largest logit and includes a separate logit for absence. No threshold on these probabilities enters the score.

The [second check](arithmetic.md), specified before opening the reference boxes, replayed each single-precision call with exactly the saved probabilities for its selected alternative and for absence. All positions and abstentions agreed. Two evaluations in double precision agreed within 1.17 × 10⁻¹². The largest departure of a single-precision distribution from unit sum was 0.000137. Rescaling those probabilities by their sum in double precision left at most 1.81 × 10⁻⁸ error on the selected alternative. This isolates most of the discrepancy to normalization. The [receipt](verified.json) records both tests. The release preserves the original probabilities, which have no calibration guarantee.
