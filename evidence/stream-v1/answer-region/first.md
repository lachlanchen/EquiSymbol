# Holding the first observation fixed

The [independent replay](seal.json) found that changing a printed question changed 136 first observations and 113 of the corresponding Before masks on the 1,131 validation requests. All intervention answers with and without observation agreed. A future question is invisible to an ideal causal prefix. Finite precision and changes in kernel shape or scheduling can complicate this comparison. We test sensitivity to the changed measurement, without inferring its cause from the correlations.

Keep the fitted coefficients, original and exchanged late observations, source annotations and answer scores fixed. Use both early observations as a common baseline in turn. For each validation question let $J_{ab}$ denote the intersection over union for the Paired field with first observation $a$ and second observation $b$. Use index 0 for the original question and 1 for the substitute. Verify both recorded diagonal masks against their original bits. Reconstruct the image-space scores of the other two combinations. Report all four means and the paired intervals for

* the registered difference $J_{00}-J_{11}$,
* the two late differences $J_{00}-J_{01}$ and $J_{10}-J_{11}$,
* their mean and the complementary mean early difference.

The average early and late differences add to the registered difference for every item. Also compute the corresponding products with the intact credit when $b=0$ and exchanged credit when $b=1$. Describe the changes within equal and unequal prompt lengths and among cases with byte-identical early observations. Equal length does not guarantee an identical visual grid. Use the original photograph clusters, seed 1200425 and 10,000 draws. This is an analysis of stored features, added on seeing the first observation discrepancies before viewing the scores. Crossed pairs can be outside the training distribution. They are not new end-to-end model runs and cannot establish causal use of a feature in the answer. No new learning, inference, benchmark entry or change to criteria.
