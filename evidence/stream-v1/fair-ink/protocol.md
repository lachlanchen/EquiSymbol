# Can the next mark become too predictable?

[Predictive reader](../ink-prediction/protocol.md) · [Path geometry](../ink-prediction/geometry.md) · [Physical alphabet](../../../radial/stream_visible_law.py)

## Objective

A printed question can admit several ordinary replies. An affinity calculated against each reference separately need not elicit their conditional distribution. If three honest readers disagree over a spelling, physical similarity among two spellings may also affect the third. Ask how much of this effect follows from the training objective even under a perfectly calibrated teacher.

At a given visible history let $P$ be the next-action law and $Y\sim P$. Use the deliberately idealized constant teacher $P$. Construct $R=0.6e_Y+0.4P$ separately at each draw. In a group of total mass $p$, the expected square root of the target mass is
$$c(p)=p\sqrt{0.6+0.4p}+(1-p)\sqrt{0.4p}.$$
It is generally smaller than $\sqrt p$. The teacher is an analytical control with access to all references. It cannot be deployed to answer a question.

Compare the expected affinity loss of the [original experiment](../ink-prediction/geometry.md) with an auxiliary loss linear in target mass. For each of the four physical resolutions use
$$S(q,r)=\sum_g \left(q_g^{3/2}/3-r_g\sqrt{q_g}\right).$$
Average over resolutions. This is a scaled [Tsallis score](https://doi.org/10.1007/s40300-014-0039-y) of power $3/2$ applied after grouping. [Pic and colleagues](https://doi.org/10.5194/ascmo-11-23-2025) describe the general principle of transforming and aggregating proper scores. In both models retain the full next-action negative log likelihood with coefficient one. Compare the physical hierarchy with the original fixed shuffled hierarchy and with four copies of the full action level. Do not change the active training comparison.

## Empirical population calculation

Run only after all four photographic releases and their assessment have closed. Use all ten original human annotations on each of the 5,000 TextVQA validation questions. Encode the actual spelling in the pinned reader vocabulary and include the final close action. Keep case, spaces, punctuation and repetitions. Report any unrepresentable response and skip its entire question. Use no consensus correction. Group at every common **action** history within each question, including empty history. At each history give every surviving annotation occurrence equal mass. A history has at most ten different successors. Each distinct successor participates in its true physical prefix groups, including any boundary and stop. Restrict analytical calculations to those successors. The model comparison keeps its full vocabulary.

At every branching history compute the affinity optimum from the stationarity equations, retaining the negative log likelihood. Require the gap between the largest and smallest marginal scores to be below $10^{-10}$ in binary64 and independently check the objective and gradient residuals. The gap bounds excess objective by the supporting hyperplane. Compare the auxiliary power optimum with the empirical law by proof and explicit marginal scores. Compare the new full-vocabulary gradient with ordinary differentiation on fixed synthetic and published alphabet examples before any empirical interpretation.

* Report probability displacement in total variation, excess expected log loss in bits and the number of histories at which a most frequent continuation ceases to be a maximizer. Count a broken tie separately from displacing every most frequent continuation. Use a $10^{-8}$ tie tolerance and publish the largest stationarity gap.
* For each question weight each history by its number of annotation occurrences divided by ten. Sum excess bits to measure excess per complete answer. Also report history-weighted total variation, all branching and unbranched histories and separate first-decision displacement.
* Compare excess bits per answer for the true hierarchy against both controls on exactly the same questions, using paired percentile intervals over 10,000 draws of whole original photograph groups with PCG64 seed 1200419. Retain all questions on a drawn photograph. Report both signs, without ranking training recipes on these labels.

These are finite-population decisions about a loss, conditional on ten available annotations. A displacement under this analytical teacher does not establish an error in a fitted network, a visual advantage, or an improvement in free reading. No image, prompt, synthesized response or annotation text is redistributed.

Use one CPU core, 8 GiB host memory, zero swap and a maximum of two hours for the empirical computation. No additional neural fit or inference enters this calculation. Preserve the already registered experiments regardless of outcome.
