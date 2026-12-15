# Can the same reader remove question-independent guesses?

The [compact page reader](../) recovered 109 of 374 additional English answers and 14 of 529 Chinese answers. Given a blank question of the same size it still recovered 18 and 5. One possible error is choosing what is visually prominent on the page regardless of the question. Can we use a second look only where the original choice is vulnerable, with the same 381,666 parameters?

## A bounded comparison

Let \(p_i\) be the reader's normalized probability of legal interval \(i\) with the intact question and \(q_i\) the probability after erasing the question under the original control. Boundaries remain visible. Use the product

\[
     a_i=p_i\,\frac{p_i}{p_i+q_i}.
\]

The fraction is the posterior probability of the intact channel in a balanced two-source mixture at address \(i\). It is not the probability that the answer is right. Only the two **normalized** distributions enter. Use no fitted confidence scaling or thresholds. Preserve address order on ties. If \(p_1^2/(1+p_1)>p_2\) for the two leading terms in decreasing probability order, the winner cannot change for any possible erased distribution. Count every row on which this test passes and verify the prediction against the actual two-channel computation. Only the modal address is certified. Full probabilities still require both views.

[Shi and colleagues](https://arxiv.org/abs/2305.14739) contrast language-model outputs with and without context. [Leng and colleagues](https://openaccess.thecvf.com/content/CVPR2024/papers/Leng_Mitigating_Object_Hallucinations_in_Large_Vision-Language_Models_through_Visual_Contrastive_Decoding_CVPR_2024_paper.pdf) compare original and corrupted images. Here both views keep the **answer pixels** intact and differ in the pictured question. Compare with the original reader, the erased channel, and an unbounded ratio \(p_i^2/q_i\) evaluated in log space. That last control is a mathematical reference, without the cutoffs or other choices of an external implementation.

## Evidence and decision fixed before computing these contrasts

Use all 2,459 mixed-font questions with a corresponding erased matrix in the [original score archive](../freeze.json). That includes 1,026 English and Chinese paired questions, 903 questions on other articles and 530 in five more languages. All have been examined previously. No new exposure or independent confirmation is claimed. Keep all original scores. This reanalysis reuses frozen logits without neural calls, uses the signed visual operands for all channels, emits every new choice as pixels through the protected endpoints, and closes the outputs before the new answer join. No answer grades are used for the calculation of a choice.

Report literal exact answers on the same criteria as the earlier report, both questions correct where available, gains, losses, the largest change from the baseline, and examples by source order. Give paired 95% intervals by article (10,000 PCG64 resamples with seed 813478). The primary test uses the shifted reader and the 374 and 529 additional articles separately. Require a strictly positive lower endpoint against the unchanged reader for each language and no drop in the counts of doubly correct articles on the original English and Chinese pairs. Also count any change to the three other compact training conditions on the same mixed cases, treating each with its own erased scores. Test the large reader on the 903 articles where both large matrices were archived. None may replace the primary reader.

On a pass, measure the short-circuit rule end to end in the portable reader before offering it. On a miss, leave the deployed reader unchanged. Fewer necessary forward passes than always reading twice would not imply any saving against the original single pass. No parameter, prior or cache learned from these cases can enter the reader.

The replay and recount each use one CPU core, 5 GiB with zero swap and at most 30 minutes. Keep private images and wording on the original machine. Publish aggregate scores, the implementation and hashes.
