# What can a second look at a written answer actually identify?

[Registered visual alignment comparison](protocol.md) · [Paired training addresses](../follow-ink/method.md)

The [earlier heading](../visual-quote/) selected one region for a whole answer. A writer can revisit a page at each step. Does the alignment objective contain any reason for such movement? Predicting a mean visual feature may add emphasis, but does it change the distribution an unrestricted model should aim for?

Derive the exact optimum and cost of merging targets for the two parts of the [training objective](../../../research/written_evidence/train.py). Use natural logarithms for location loss and the mean square per dimension of the same centred page features as the fitted reader. For each training page measure the best attainable loss by a table restricted to sharing one prediction within each of the following groups, in order.

1. One distribution for the whole page.
2. Separate distributions for the two questions.
3. For each question, separate distributions for each distinct emitted piece of the teacher answer. Repeated copies of that piece share a distribution.
4. Separate distributions for each position in that answer.

Use every one of the 3,472 original pages. Weight each question and its typed and photographed presentations equally. Within presentations weight all content decisions equally. Exclude stop, which has no target rectangle. Verify duplicate presentations by their complete targets. Use the stored pre-update page states, with the same choice of plane as in training. Recompute the finite position law using normalized positive source weights in float64. Report the largest correction, compare with the training targets, and leave the original fit unchanged.

For each refinement compute the change both directly and via the predicted group means. Check each term against the theorem to an absolute tolerance of 1e−8 on each page, with a separate 5e−6 tolerance for original single-precision input weights. Report the equal-page mean components by language, the proportion due to each refinement and counts of repeated pieces. Keep any zero gains. A partition uses target information on purpose. This is an empirical limit on the cost of a shared readout, with no test of correctness on new answers. A predictive benefit still has to come from the registered held comparison. Run with one CPU, no GPU, 8 GiB host memory, no swap and at most 90 minutes. No answer generation or new training.
