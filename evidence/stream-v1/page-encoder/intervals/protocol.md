# Let every drawing in a quotation vote on its endpoints

A short answer in Chinese can fit inside a longer true statement. The [page reader](../questions/) often returns that statement. On 650 mixed Chinese questions it included a complete answer 331 times. In 146 of those it missed both endpoints. The [ten-coefficient correction](../extent/) changed the distribution over lengths but did little for exact answers. In the two [paired training collections](../glance/parallel/), CMRC has a median answer length of 12 glyphs and DRCD four. The reader must learn which region the question singles out under this variation.

[FCOS](https://arxiv.org/abs/1904.01355) estimates objects from locations in an image. [ActionFormer](https://arxiv.org/abs/2202.07925) locates actions in time. Here the object is a quotation that changes with the question. We give every glyph inside a proposed answer a vote on both distances to its boundaries, in addition to the joint score of the two boundary states. All candidates keep the original scan positions. The experiment tests the value of these votes at prediction time against the same instruction during training.

## Single change to the shifted reader

Let $h_i$ denote the existing 64-component question-conditioned visual state. A shared affine map with 193 outputs produces a scalar $b_i$ and two categorical offset distributions, $L_i$ and $R_i$, on distances 0 to 95. These require 12,545 weights including biases. Retain all 381,666 existing parameters, structural markers, image measurements and the same eligibility mask on intervals.

For a legal inclusive interval $[s,t]$ define

$$
 V(s,t) = \frac{1}{t-s+1}\sum_{i=s}^{t}
   \left[b_i+\log (96L_i(i-s))+\log(96R_i(t-i))\right].
$$

The normalization measures the geometric mean of local support. For the left contribution, gather the offset $d$ from the position $s+d$ and scan the offsets for each start. For the right, reflect the indexing and gather the final sums by endpoint. This computes votes for the entire band in $O(TW)$ arithmetic at page length $T$ and maximum answer width $W$. Explicitly score the same alternatives in a fixture. Check derivatives against a separate implementation, including masked cells and ragged multiple answers.

Each example supplies every exact answer location. Draw an interval uniformly from these, then a glyph uniformly within it. The auxiliary loss is the expectation of

$$
 \mathrm{softplus}(-b_i) - \tfrac12(\log L_i(i-s)+\log R_i(t-i))
$$

plus mean $\mathrm{softplus}(b_i)$ over all real passage glyphs. The negative class is a uniformly chosen glyph, so the optimal membership score is a log density ratio. No negative label declares a repeated answer wrong. Use the exact expectations. Add this auxiliary loss with coefficient one.

## Matched learning comparison

Preserve the 14,830 paired continuation steps, input tensors, full starting shifted checkpoint, dropout stream, optimizer settings and [agreement loss](../glance/parallel/plan.md) of **Together**. All arms learn from the same English and Chinese questions. Initialize the new projection identically with zero bias and Gaussian weights of standard deviation 0.02 on a separate random stream. The comparison has three arms.

* **Together** is the previously scheduled reader. It has no auxiliary loss.
* **Teach** adds the auxiliary loss. Only the endpoint score enters the answer and consistency losses. Remove the extra weights in deployment.
* **Vote** also adds half of $V$ to the original logits before computing these losses and at inference. This is the primary method. Also remove the votes from its already learned scores at inference as a diagnostic.

Freeze arms and data before collecting any new predictions. Exclude final DRCD test materials entirely. Use no partner weights, answer list, transcription, language field or nearest labelled training article in the decision. Keep signals from erasing the entire question separately. A legitimate final answer is the original strip at the winning legal source address. Match each score record to the actual byte content and boundary coordinates.

## Independent article test

Use the original development file of [Baidu DuReader Robust](https://github.com/baidu/DuReader/tree/master/DuReader-Robust) for noncommercial research only. Retain the archive, wording, coordinates, pictures, outputs, article identifiers and per-question scores locally. Publish aggregate counts, code and digest receipts. The Baidu data never enter a fit. The exercise does not include any clinical or professional interpretation. This corpus was located in an earlier search for multi-question Chinese passages. A prior inspection of its availability does not constitute a model comparison.

Start with every development question. Require one full question and one original passage that the existing visual shaper can display within 960 cells, without missing outlines. Require at least one answer in the publisher's list with an exact occurrence at a legal interval of at most 96 cells. Keep all literal alternatives and occurrences. Group by normalized passage and original document. Connect duplicates by common questions and common normalized runs of at least 64 characters. Retain the first eligible question in publisher order in each component. Check for overlap with that archive's training text, the actual bilingual and paired pointer training documents, earlier reading questions, Baidu 2.0 supervised material and the indexed language pretraining streams. Record exclusions and any uncertain exposure before inference, with details in the source plan. Keep one cohort with all the screened eligible examples and a separate strict cohort without detected exposure. Use the latter for decisions, requiring at least 200 distinct components. If insufficient, report a descriptive result and retain prior defaults.

The secondary test reuses the [903 MLQA articles](../glance/sources.md) outside the 344-question boundary calibration and reports them separately by language. These articles are the prospective test for the earlier interventions. Do not use these results to set coefficients. Keep their 300 additional reserved observations separate. Use source and output SHA-256 commitments for all comparisons, plus a source-only guard for the new reference store until both releases are sealed.

Give exact interval matches, mean maximum overlap (intersection over union), trials with a correct phrase inside excess material, individual boundary matches, errors with both edges wrong, mean answer length, original versus erased question and effects on identical answer pictures. Check first-address, inclusive and empty-question conventions explicitly. For the primary test require the lower limits for **Vote** minus **Teach** and **Vote** minus **Together** both above zero on the strict DuReader cohort. Require lower limits above −3 points on both MLQA languages against Together and above zero versus Vote's own erased-question condition on the three panels. Use 10,000 paired article resamples in fixed source order with NumPy PCG64 seed 834821 and 95% percentile intervals. Give all contrasts. Do not select a replacement primary arm. Any failure leaves the primary method an optional comparison. No statement about free dialogue follows from correct quotation.

Each new optimization uses one RTX 4090 D with a limit of 18 GiB allocated, up to two host CPU cores, 14 GiB RAM, zero swap and 60 minutes. Reserve up to 90 minutes under the same limits for the output collection. Use one CPU with at most 6 GiB for up to 90 minutes per separate data or evaluation stage. Record board and process costs. Measure latency on one CPU and one GPU using the same addressed queries and separate out input work, endpoint calculation and interior scoring. A compact weight count alone does not meet a speed claim.
