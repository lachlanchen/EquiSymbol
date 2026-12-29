# Predicting linked positions on document photographs

A joint distribution over which marks belong together assigned much more probability to the labelled paths. It did **not** reliably select better answers. The existing Predict reader stays in place. This repeated development comparison changes the law used for choice and retains the original exposures, images and labels. [Plan](protocol.md) · [method and proof](method.md) · [scores](result.json) · [recount](check.json)

## What did the model actually return?

Each pair in the table gives address F1 / ordered character F1 in percent, one vote per request. The former compares mapped positions and the latter compares the resulting strings by longest common subsequence. Both use the native reading at the selected sites. Broken keeps the Coupled site marginals but removes dependence for the decision. Field uses the earlier decision on the new scores. Mode is the most probable complete path. The last two columns substitute a different question or page from the same group. The three panels were fixed before this experiment. The smaller one is descriptive.

| Panel | Independent | Coupled | Broken | Field | Mode | Predict | Other question | Other page |
|---|---|---|---|---|---|---|---|---|
| Screen (320) | 47.33 / 55.83 | 46.67 / 54.28 | 46.81 / 54.37 | 47.00 / 54.81 | 35.19 / 39.39 | 48.09 / 55.57 | 12.69 / 18.55 | 0.00 / 7.71 |
| Neighbours (384) | 50.16 / 59.05 | 51.09 / 59.51 | 51.29 / 59.54 | 51.49 / 59.95 | 40.00 / 45.56 | 51.83 / 60.60 | 12.41 / 19.68 | 0.00 / 7.82 |
| Other (21) | 44.59 / 49.64 | 46.98 / 52.30 | 46.75 / 52.22 | 47.12 / 52.17 | 45.22 / 47.30 | 48.42 / 51.50 | 8.63 / 16.36 | 0.00 / 4.57 |

The differences below give Coupled minus each alternative in percentage points, paired 95% intervals (10,000 within-panel question draws, PCG64 seed 612337) and the number of wins/losses. Ties stay in the mean. The substitution comparisons show conditioning on both inputs. The primary learning and decoding comparisons each fail to give strictly positive lower limits in both panels.

| Panel | Alternative | Address | Ordered characters |
|---|---|---|---|
| Screen | independent | -0.66 [-2.48, 1.17] (113/112) | -1.55 [-3.24, 0.16] (121/134) |
| Screen | broken | -0.14 [-0.50, 0.23] (48/60) | -0.09 [-0.46, 0.28] (64/61) |
| Screen | predict | -1.42 [-3.32, 0.45] (106/123) | -1.29 [-3.05, 0.48] (123/138) |
| Screen | other_q | 33.98 [30.00, 37.97] (241/24) | 35.73 [32.03, 39.44] (275/35) |
| Screen | other_p | 46.67 [42.91, 50.44] (261/0) | 46.57 [43.29, 49.84] (305/12) |
| Neighbours | independent | 0.93 [-0.70, 2.61] (133/124) | 0.46 [-1.25, 2.14] (142/146) |
| Neighbours | broken | -0.20 [-0.78, 0.26] (49/55) | -0.03 [-0.64, 0.58] (56/60) |
| Neighbours | predict | -0.74 [-2.38, 0.91] (134/137) | -1.08 [-2.77, 0.60] (140/157) |
| Neighbours | other_q | 38.67 [35.07, 42.35] (286/31) | 39.83 [36.43, 43.29] (338/40) |
| Neighbours | other_p | 51.09 [47.62, 54.61] (316/0) | 51.69 [48.64, 54.68] (371/11) |

Normalized whole-string matches were 11/320 and 15/384 for Coupled, 10/320 and 14/384 for Predict. Neither had a whole match among the other 21. Re-reading the same selected sites with the separate Predict optical refinement gave ordered character F1 of 53.76% and 58.77% for Coupled versus 54.93% and 59.84% for Predict.

## Why the likelihood result is insufficient

The Coupled path loss fell to 0.02719 and 0.03125 nats per site against 0.15008 and 0.16567 for Independent. Breaking the edges while keeping the predicted site probabilities gave 0.14645 and 0.16570. Most of this difference therefore comes from the probability of neighbouring decisions occurring together. Marginals can remain poor even when a long run becomes much more likely. The reward guarantee is relative to the reader’s own distribution. A perfectly solved decision problem for that distribution can still give the wrong answer to a user.

Both terminal networks have 80,325,234 stored parameters and 6,070,286 buffer entries. The 577 parameters for an edge were frozen in Independent. Each ran 16,374 updates on 11,105 admitted training examples, under the original order and masking schedule after a [reset preflight](preflight.json). The [Independent](independent.json) and [Coupled](coupled.json) jobs took 823.7 and 827.1 s on one RTX 4090 D, with peak allocations 3.86 and 3.89 GiB. [Prediction and return](write.json) took 205.1 s for the full comparison from the prepared observations. Median ms per request for network / choice / writing in the Coupled path were Screen 6.12 / 1.21 / 11.08 and Neighbours 6.10 / 1.15 / 10.60. These times exclude the initial page observations. [Verification](seal.json) records the checks of the returned pixels and unpruned comparisons. The independent score pass over both transcriptions, all eight choices and all 725 requests reproduced the decision. The models, identification details and private streams remain local.
