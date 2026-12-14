# Should an unseen sign pass through in its original form?

The [full inventory test](../../outside/) placed the right answer in every gallery. It still returned three wrong pictures. If the right picture is absent, forced retrieval always gives the wrong reference. A visual language system can keep the actual glyph. Test that option on real ideographs outside the two earlier character inventories. This is a separate experiment, registered before training the [compact eye](../design.md). It changes no earlier split or decision.

## Two prints per identity

Use the 2,257 identities with both [original and additional printing](../reservation.json). Do not open the private correspondence until the three closed-set studies have been signed and graded. Order the 2,257 reference pictures by the SHA-256 of the ASCII string “retained-reference-v1/” followed by the lowercase hex glyph digest, with original bank position last for ties. The first 801 in this order form the gallery. Both views of every other identity lack a corresponding entry. Preserve full resolution throughout.

Reserve the sampling randomness as a recorded draw before inference. Use 808 steps of a partial Fisher–Yates shuffle on 1,456 positions, each step drawing uniformly from the remaining positions. Use the first 808 for calibration and the remaining 648 for assessment. The sampling unit is an identity. Keep the two views of any identity together. Both the gallery and all optical scores must be independent of this random split. Use the original input order for every embedding and the same reference matrix in every comparison. Scores are frozen before the draw is applied. Do not use a new draw for ties or after seeing a result.

## Selection and release

For each of the original eye, recurrent eye and normalized pixel baseline, take the top two cosine scores of the paired views against the new bank. Keep the larger score $s$ and its lead $g$ over the second. Use the two views within each image exactly as before. The two typefaces yield separate decisions. Compare forced selection to two cutoff rules, one on $s$ alone and one on $g/(g+\max(1-s,2^{-20}))$. Higher means stronger evidence. The latter is a bounded version of a nearest-neighbour distance ratio. For both rules require a unique winner and a strict inequality above the cutoff. Otherwise return the original question image. A rejected mark carries no inferred name. Addresses 0 to 800 select the corresponding gallery picture. Address 801 retains the incoming glyph at that position. Recover every choice from the balanced factors before using it. Preserve the ordered source and returned RGBA planes in independently decodable frames, including alpha. Keep the nearest proposal and margin for diagnosis.

For each missing identity score the stronger of its two prints, so either false assignment counts against the identity. On calibration, take the first, fourth and eighteenth largest such scores for the 1%, 2% and 5% limits respectively. The **primary** setting is 2% with the distance ratio. Ties at any cutoff keep the input. The other settings measure sensitivity. No refit and no selection by outcome.

## Why the finite check covers both prints

Fix one score list. Sort the 1,456 missing identities from high to low, breaking ties before the draw. To wrongly return a gallery picture on at least $m$ different assessment identities at a cutoff equal to the $k$th highest calibration score, the first $m+k-1$ positions must contain at most $k-1$ calibration identities. With ties or a nonunique first choice this implication still holds. Therefore the probability over the random split is bounded above by

$$\frac{\sum_{j=0}^{k-1}\binom{808}{j}\binom{648}{m+k-1-j}}{\binom{1456}{m+k-1}}.$$

At $(m,k)=(7,1),(13,4),(33,18)$ the sum of the three bounds times six is below 0.048. This covers both scores and all three optical encoders together. It is a design guarantee on these fixed identities over one uniform split. The two views need no independence. It says nothing about a different gallery or the error rate on characters that do have an entry. Report the observed fractions separately for each print and jointly. Report the exact integer bounds and verify small populations exhaustively.

## Usefulness

Require at most 12 false assignments among 648 missing identities at the primary setting. For the 801 represented identities, require both views to select their correct picture for at least 80% of identities, with a wrong gallery selection on either view for at most 1%. Require exact agreement of the factor addresses, retained images and frame replay. Evaluate each learned eye on its own terms. Compare recurrent minus original and recurrent minus normalized pixels for two correct views by 10,000 paired percentile draws over represented identities (NumPy PCG64 seed 20270201). Require the lower bounds above −2 percentage points and zero respectively to call the compact replacement competitive. Report partial returns, misses, exact print-specific counts, and the first failure and success in fixed reference order in each group. Do not count retention as recognition. If the decision fails, keep the original pictures and decline any automatic-replacement claim. Report the principle separately from deployment.

One processor core, 5 GiB host memory, zero swap and 40 minutes for each phase. Reuse the fitted states directly. No GPU, model training or added weight. Preserve the primary body of evidence unchanged. Public evidence uses hashes, aggregate measurements and font-rendered illustrations with attribution.

## Related work

Nearest-neighbour ratios have been used for [image matching](https://www.cs.ubc.ca/~lowe/papers/ijcv04.pdf) and [open-set classification](https://doi.org/10.1007/s10994-016-5610-8). For rank calibration see [Bates et al.](https://arxiv.org/abs/2104.08279) and the [design-based account of Wieczorek](https://www150.statcan.gc.ca/n1/en/pub/12-001-x/2023002/article/00007-eng.pdf). The question here is whether a missing visual symbol can remain a visible and machine-readable output, at a measured cost in substitutions, over more than one printing of the same mark.
