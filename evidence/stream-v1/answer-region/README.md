# Where to look for the answer

[How to try it](usage.md) · [Prior plan](protocol.md) · [Model and training](method.md) · [Stability and proof](stability.md) · [Results](result.json) · [Independent calculation](recount.json)

The reader received 1,131 questions and photographs from people who are blind. It proposed an area for inspection in 1,070 cases. With the question in print, average agreement with human replies was **77.67%**. The suggested region had a mean intersection over union of **50.18%** with the area marked for the answer. In **446** cases the reader earned full answer credit and marked a region with overlap of at least one half.

[![Question, glyph answer and predicted area in the reading desk](browser/1-region.png)](browser/1-region.png)

### Inspect the original outputs

The [five prompts](examples.md) were fixed before this run on public material. The predicted area can be inaccurate even with the right word. The selected camera region shows both [part of the spoon and much of the cup](examples/1/region.png). [Using those pixels alone](browser/next.png) for a new question produced “coffee”. A [second request](browser/2-region.png) about the inside of the cup elicited “white”. [The Chinese question about the saucer](browser/3-region.png) elicited “red”, with the cup still prominent in the predicted area.

On [a table](browser/4-region.png) the reader gave **53** but returned [pixels containing 77 and 76](examples/4/region.png). For another cell it gave 63.1 and no region. [Six separate readings](browser/5-agreement.png) using a higher resolution all gave the correct 63.4. Those six readings use three sets of weights on two presentations. They can [agree and still be wrong](../checked-answers/).

All four private checks reproduced the original answers and masks. The public browser and command-line checks matched on the five requests, including the mistakes. We also compared ordinary conversation before and after opening the photo controls. The [first reply](browser/before.png) and [last reply](browser/after.png) to a question without an uploaded page were identical. The initial browser test tried to download the hidden question packet. We corrected the test to select the visible answer and repeated the check from a fresh installation. [Command-line record](product.json) · [Browser record](inspection.json).

The full set of criteria for a spatial advantage was not met. After, which uses the final observation and a local contrast, had higher overlap (51.78%) and 469 joint successes. Paired gained 3.01 points over Independent but lost 1.60 to After. Measuring the field preserved all 916 decisions on the intervention subset.

## What changes with the question?

A photograph and a pictured question enter the [Ink reader](../ink-prediction/). A new model reads signals at two instants, when the photograph ends and after the question. For each patch we retain the 1,152 initial query–key scores and their changes. A single fitted linear function also sees five coordinates including the intercept. The score at each patch affects its neighbours. The [calculation](method.md) derives the interaction from the equilibrium of sites with two states. All sites update together 96 times. No generated word enters that decision. The resulting map is a prediction of the annotation. Agreement alone cannot show why the backbone answered as it did.

Overlap is the fraction of the union shared by prediction and annotation, computed in original image pixels. Area is the fraction selected. Joint credit is the per-question product of overlap and answer credit. The column Both counts cases with at least half overlap and full answer credit. Area, overlap and joint credit are in per cent. The final column gives Paired minus each row in percentage points with a 95% interval.

Field | Overlap | Area | Joint | Both | Empty | Overlap difference
---|---:|---:|---:|---:|---:|---:
Paired | 50.18 | 32.80 | 40.09 | 446 | 61 | —
Independent | 47.17 | 33.68 | 37.68 | 405 | 11 | +3.01 [+2.58, +3.44]
Interaction switched off | 47.79 | 33.99 | 38.18 | 413 | 4 | +2.39 [+1.87, +2.90]
Before | 45.74 | 32.05 | 36.57 | 388 | 16 | +4.44 [+3.45, +5.43]
After | 51.78 | 33.68 | 41.43 | 469 | 61 | -1.60 [-2.31, -0.89]
Location alone | 13.12 | 8.89 | 10.24 | 4 | 0 | +37.06 [+35.32, +38.80]
Whole photograph | 33.42 | 100.00 | 27.34 | 250 | 0 | +16.77 [+15.30, +18.19]

Independent uses both observations and learns from scratch without interaction. Switching off the interaction at prediction time holds the Paired weights fixed. Before and After use just one observation and its local difference from the neighbourhood. Each of the four fitted image fields uses 2,309 parameters. The location model uses five. The mean annotated area is 33.42%.

Question | Overlap | Joint | Both | Missed region | Empty
---|---:|---:|---:|---:|---:
Substituted | 41.46 | 10.23 | 104 | 55 | 31
Printed | 50.18 | 40.09 | 446 | 84 | 61
Typed | 39.24 | 33.48 | 341 | 116 | 95

With a different question about the same image, 1096 Paired masks changed. For Before, 113 changed. Later questions cannot affect a causal prefix in exact arithmetic. The first observation changed in 136 of the actual calls. The [numerical check](seal.json) counts raw changes and threshold ambiguities separately.

## Did the words change too?

Each question has ten reference answers. These are local validation results and carry no leaderboard standing. We use the [stopped score](../ink-prediction/protocol.md) and give zero credit to missing stops and empty answers. The last column retains the earlier MMF normalisation for comparison. Substitution changes the question at input but keeps the references and photograph fixed. It deliberately mismatches the query to the target.

Question | Count | Agreement (%) | Full | Zero | Rejected | MMF (%)
---|---:|---:|---:|---:|---:|---:
Substituted | 1131 | 21.64 | 218 | 856 | 1 | 21.64
Printed | 1131 | 77.67 | 820 | 204 | 2 | 77.67
Typed | 1131 | 82.26 | 874 | 154 | 2 | 82.26

Difference in percentage points | Estimate and 95% interval | Gains | Losses
---|---:|---:|---:
Printed − substituted, overlap | +8.72 [+7.48, +9.96] | 720 | 363
Before − Before on substitution, overlap | 0.00 [-0.04, +0.03] | 58 | 48
Printed − substituted, answer | +56.04 [+53.07, +58.97] | 698 | 19
Printed − substituted, joint | +29.86 [+27.74, +31.86] | 775 | 102
Printed − typed, overlap | +10.94 [+9.90, +11.98] | 773 | 270
Printed − typed, answer | -4.59 [-6.53, -2.75] | 59 | 119
Printed − typed, joint | +6.61 [+5.33, +7.87] | 622 | 309

## Does the comparison depend on familiar prompts?

We left every benchmark photograph out of region fitting. The [question check](questions.md) groups the same 1,131 requests by an exact match to the training rendering. It was added during verification. On 514 questions with new renderings (509 distinct), answer credit was 76.58% and Paired overlap 41.33%. On 617 with repeated renderings (216 distinct) the two figures were 78.59% and 57.55%. The groups differed in content. Paired gained 2.35 [1.63, 3.08] overlap points over Independent for new renderings and 3.56 [3.04, 4.06] points for repeated ones. After still performed better in both groups. [Question results](questions.json).

[Crossing the stored measurements](first.md) tests the first observation discrepancies. All 136 changes occurred among the 178 prompts whose length changed. The 953 requests of equal length had identical first readings. Averaging over either first reading held fixed, the later observation contributed 8.71 [7.47, 9.95] of the 8.72 points lost on substitution. The early contribution was 0.011 [−0.012, 0.034] points. The crossed inputs are numerical controls, outside the original set of measured forward passes. [All four combinations](first.json).

## A test with part of the image missing

On a fixed subset of 256 requests we compared erasing the proposed area with erasing the same mask shifted by half the height and width, with wraparound. This preserves area but may erase some of the same pixels. The unmodified comparison without the additional measurements reproduced 256 answers and 256 glyph packets.

Question | Count | Agreement (%) | Full | Zero | Rejected | MMF (%)
---|---:|---:|---:|---:|---:|---:
Intact without spatial output | 256 | 74.84 | 176 | 53 | 2 | 74.84
Erase predicted region | 256 | 30.08 | 68 | 171 | 1 | 30.08
Substituted | 256 | 22.07 | 49 | 191 | 1 | 22.07
Printed | 256 | 74.84 | 176 | 53 | 2 | 74.84
Erase displaced region | 256 | 68.55 | 159 | 70 | 2 | 68.55
Typed | 256 | 81.37 | 193 | 35 | 2 | 81.37

The difference between displaced and targeted erasure was **+38.48 [+31.88, +45.08]** points in answer agreement. The selected pixels mattered more under this intervention. The fill itself can change the distribution of images seen by the reader. We cannot identify a uniquely necessary set of pixels.

## Data, uncertainty and cost

Chen and colleagues released the [VizWiz answer grounding collection](https://vizwiz.org/tasks-and-datasets/answer-grounding-for-vqa/) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We removed 26 training rows duplicated in validation by decoded pixels. That left 6,468 training questions and 1,131 validation questions on 1,128 distinct images. Of those validation questions, 0 showed photographs identical to earlier adaptation images. Pretraining exposure is unknown. No test questions were used.

Ten thousand paired resamples drew photographs, retaining their questions. The 95% intervals describe variation across photographs with the fitted weights fixed. They are marginal intervals. All 4,161 generated answers and 20,358 region outputs were closed before assessment. The independent calculation checked 16 intervals. The largest difference was 5.00e-16.

One 24 GB RTX 4090 D | Process seconds | GPU board kJ
---|---:|---:
Record training features | 1334.65 | 331.01
Fit all five fields | 40.02 | 4.63
Predict answers and masks | 1221.70 | 277.61

Recording features and predicting answers use an 8B reader. The separate fit on 3,195,194 sites took 8.00 seconds across all five heads, excluding setup. The file with all coefficients occupies 74,288 bytes. The cost of that file excludes the visual backbone, language model and learned adapter. Energy readings cover the board, including concurrent board activity, and exclude the host.

On printed questions the median measured time through all six region maps was 267.17 ms per request, of which the median computation after the reply was 51.28 ms. The total includes preparing the model inputs and generating the reply. Neither time includes writing the final archive.

Do not rely on this model for consequential decisions. The collection measures agreement with recorded answers and regions. We have no evidence of benefit to users in a deployment.
