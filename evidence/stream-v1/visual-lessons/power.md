# Does a proper visual score improve answers on real charts?

[Original comparison](protocol.md) · [Reversal of a writing decision](../fair-ink/geometry.md) · [Proof and numerical checks](../fair-ink/proof.json) · [Training implementation](../../../equisymbol/visual_dialogue/proper_prediction.py)

This addition precedes preparation of the chart lessons, both fits, all ChartQA outputs and access to the larger photographic model scores. It leaves the original charts, prior backbone selection, personal learning procedure, comparisons and decision rule unchanged. A new fourth arm tests what follows from eliminating one source of population bias. The preceding counterexample concerns an exact conditional distribution. Real learners share parameters, see few references, optimise for one pass and use a fallible teacher. Better answers need to be measured.

## Single change

Start from the very same Ink release. In a separate process train the same update on the exact same personal lessons in the same order. Use the same one-card budget, optimizer reset, schedule and interruption after update four. Replace the mean square-root affinity penalty by the following score at each of the four physical resolutions. For target group masses $r$ and forecast masses $q$, use

$$
\sum_g \frac{(\sqrt{q_g}-\sqrt{r_g})^2(\sqrt{q_g}+2\sqrt{r_g})}{3}.
$$

Average over levels. Keep the complete negative log likelihood, teacher mixture and per-answer reduction. The term depending on the target alone makes each auxiliary score nonnegative. It does not affect learning. This formula changes both the shape and relative magnitude of the penalty. A difference in replies cannot be attributed to propriety alone. Compare the final weights without checkpoint selection.

## Additional observations

Measure all 960 human ChartQA questions in the same three views, and all 256 natural photographs in both views. These add 3,392 individual responses. Verify all 13,056 recorded responses and bind both weight sets before any ChartQA scoring. For each of the two ChartQA fits compare the count of complete correct replies with both earlier models and with the fit's own image exchange. Also compare the proper score directly with the original continued fit on the same chart and on each of the two photographic presentations.

Use the same completion rule, metrics and 10,000 common draws of entire original pictures as in the original plan. Repeat its six required lower limits for the power arm. For evidence favouring the new training score additionally require a strictly positive paired lower bound against the affinity fit for pictured chart questions and lower bounds of at least −0.02 against affinity on typed chart questions and on both forms of the scene photographs. Require all ten conditions together. A failure keeps the power fit experimental. Report all components, failures and directions without choosing a new default.

The original three-model decision will still be published. Release both fitted updates and aggregate scores under their original terms. The theorem and the population analysis remain separate. Every phase uses the same computational and privacy limits as the original study.
