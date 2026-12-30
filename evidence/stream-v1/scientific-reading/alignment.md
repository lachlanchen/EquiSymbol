# How close must the prediction be?

A model can optimize alignment with a teacher and still retrieve a wrong paragraph. The obstacle may be the question projection, a target shared by quite different questions, or the strong lexical evidence of a distractor. Can we put the alignment error and the retrieval decision on a common scale?

Add a diagnostic to the [registered index experiment](protocol.md) before training. Retain a copy of the final moving-average region projection in each of the two predictive fits for offline analysis. This copy is never in the index or answer application. The registration does not change the updates, forward pass, data, reader or decision rule. Use no development annotation until after the independent [output checks](../../../research/scientific_reading/seal.py).

## Separating an answer from its rivals

Use the actual 48-dimensional projections of the question and the regions. Treat a segment as a fixed local score plus a linear form in the question vector. Hold the physical matching features fixed. In the diagnostic use float64 for the local output and stored embedding coordinates, leaving the published float32 ranks unchanged. Report any differences. Keep scores on exactly the same visible candidates as the frozen run. Normalize vectors to norm at most one and report the largest correction.

For a unit target \(t\), a question code \(q\) with \(\lVert q\rVert\le1\) and a rival piece \(j\), let \(g_i(q)=a_i+v_i\cdot q\) be the score of accepted piece \(i\) minus the rival score. If \(j\) beats or ties all accepted pieces then every set of nonnegative coefficients satisfies
\[
 q\cdot t\le\left\|t-\sum_i\lambda_i v_i\right\|-\sum_i\lambda_i a_i .
\]
Thus the right hand side gives the highest alignment compatible with that mistake, or an upper bound on it. Count a competing field once if any of its pieces remains possible. If fewer than five fields remain, the current loss already rules out a miss. Use the strict comparison with ties retained as risks. Compare individual positive pieces with the mean constraint and with uniform mass per field, divided within field. Take the best certified bound over these directions, with scalar multipliers zero and \(2^j\) for integer \(j=-14,\ldots,14\). Include the elementary test that a fixed local score gap exceeds the norm of the corresponding difference. Leave all comparisons within \(10^{-5}\) of an inequality boundary uncertified. Check every certified retrieval against the real ranking and retain all differences.

## Where information is lost

Use the same correct evidence target in both diagnostics, including Displaced. Form the stopped terminal teacher mean over visible accepted fields with equal field weight and uniform within-field weights. Omit a missing field from this *diagnostic mean*, report losses and keep all cases in the ranking score. Count a zero target norm separately. Repeat with the accepted and donor target at fixed question, using the next available question with different visible evidence on the same article. This moves no input or ranking. Keep the original questions and response packets private.

Report per release and rendering the number of questions with available targets, the mean cosine error, the margin against the other question's target, and actual, certified and target-substituted hits among the first and first five fields. Include the limit from local evidence alone. The target substitution is an annotation-assisted counterfactual for this particular intervention. A target can also hurt. It cannot be used as a practical reader. Losses and comparisons here condition on pages with visible evidence and a measured question. This is an explanation of existing decisions. It cannot qualify a system or supply a success missing from the primary test. Use one CPU and at most 11 GiB without swap for the post-test calculation.
