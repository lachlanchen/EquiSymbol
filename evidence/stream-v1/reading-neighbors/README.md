# Guessing a mark from both sides improves recognition, with little effect on answers

We trained a predictor to infer the identity of one visual mark using only the observations on its left and right. It saw 11,073 distinct printed pages, 21,203,268 locations and 19,197,673 weakly assigned directions. The original camera and the question reader remained frozen. The two flanks predict a distribution for the missing observation. A prior correction [combines it with the local image](identity.md). Replacing 128 locations in the preflight left their own predicted representations unchanged and changed neighboring predictions.

## What grew more accurate

On the next 384 eligible DuReader images after the 768 earlier sources, mean first-choice accuracy over pages rose from **81.89% to 82.60%**. The paired gain was 0.719 percentage points (95% interval 0.606 to 0.841). Moving predictions half a page away gave 78.49%. The correct surrounding marks helped on 305 pages, hurt on 66 and left 13 unchanged. Of 616,746 aligned locations, 9,085 errors were repaired and 4,884 correct choices were lost. These labels come from alignment with print. They can be wrong. The optical alternatives contained the assigned direction at 541,494 locations. Changing the weights on those alternatives cannot recover a missing direction.

## Where the gain stops

Every row uses the same 384 requests and returns the selected original image regions. Ordered F1 uses a longest common subsequence after normalization. The exact columns count entire answers, first literally, then after normalization.

| Location decision | Reading of those locations | Address F1 | Ordered F1 | Literal | Normalized |
|---|---|---:|---:|---:|---:|
| Original | Each returned image on its own | .5183 | .5921 | 10 | 11 |
| Original | Original page camera | .5183 | **.6060** | **13** | **14** |
| Original | Adjacent marks | .5183 | .6054 | 11 | 12 |
| Original | Rotated neighbors | .5183 | .5879 | 9 | 9 |
| Reweighted | Adjacent marks | .5198 | .6064 | 10 | 12 |
| Reweighted | Each returned image on its own | .5198 | .5936 | 9 | 11 |
| Different question | Adjacent marks | .1365 | .2155 | 2 | 2 |
| Different page | Adjacent marks | .0000 | .0680 | 0 | 0 |

At unchanged locations, predicting from neighbors beats reading the crops separately by .01334 ordered F1 [.00912, .01816]. The gain relative to reading those sites on the original page was −.00052 [−.00306, .00188]. Using the correction to change the selected regions as well added .00096 [−.00537, .00694] relative to correcting only after selection. Of the three [registered decisions](protocol.md), only mark recognition passes. The application retains its original selection and transcription. This is evidence for local visual prediction on these materials. It offers no basis for a general language advantage.

## Reproduction and limits

Six passes took 8,808 updates and 99.57 seconds of training on one RTX 4090 D. The 1,517,537 extra parameters brought the reader to 83,449,887. The local weight file is 6,076,628 bytes. On the evaluation run the added predictor took 34.7 ms on its first call and a median 3.24 ms across all 384 pages. Median camera time was 156 ms. The complete four-condition evaluation and additional application calls took 146.39 s after loading. Whole-board increments were 24.92 kJ across the training measurement and 18.57 kJ across evaluation. Neither includes host energy. All 32 direct calls on the first sixteen pages matched the evaluation paths. The [recount](verification.json) checked 3,072 answers, 1,536 masks and 42 intervals from the released measurements and private original outputs. Source style is familiar from earlier development work.

[Reservation](reservation.json) · [Reset check](preflight.json) · [Fit](fit.json) · [Outputs](write.json) · [Pixel replay](seal.json) · [Results](result.json) · [Training and evaluation](../../../research/reading_neighbors/) · [Optional reader](../../../equisymbol/document_eye/reread.py)
