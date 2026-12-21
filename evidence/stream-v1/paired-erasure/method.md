# What an erasure can establish

[Experiment](protocol.md) · [Six checked statements](proof.json) · [Lean](../../../research/formal/PairedErasure.lean) · [Recount from anonymous frequencies](../../../research/paired_erasure/recount.py)

Imagine that removing an upper line makes every question equally difficult, or that copying a date is always harder. A comparison of the two diagonal cells confounds these effects. Instead, read both questions under both erasures. List the four successes as `a b c d`, first the date question under each erasure, then the amount question. Each row starts with the date region hidden.

The contrast \(D=(b+c-a-d)/2\) ignores any sum of a row effect and a column effect, even if both differ from one page to another. Conversely, every real table with zero contrast has exactly that additive form. The upper left, upper right and lower left cells determine the fourth under additivity. Among linear scores that vanish on additive tables, requiring score one for `0110` fixes all four coefficients. This characterisation does not extend to nonlinear transforms or to a claim about human reading.

## One high mean can hide many partial responses

A score of one requires `0110`. A score of one half can arise from `0100`, with only the date question showing the expected behaviour. If the mean score is \(m\), **at least** a fraction \(\max(0,2m-1)\) must be fully reciprocal. For each page, twice the score minus one is bounded above by the indicator for `0110`. Sum this inequality over pages. Mixing the two displayed patterns attains the bound between one half and one. A positive confidence interval alone does not guarantee any fully reciprocal page. Report both individual patterns and the interval. Missing regions, the failure of an initial answer to stop, and repeated information can all suppress the contrast.

## Independent calculation

For each receipt the four strings in the public frequency table describe, in order, unchanged visible output under Across and Address, then correct output under Across and Address. Each string uses row-major order. The production calculation sorts by this joint pattern, resamples **receipts** and evaluates the two methods on the same draws. The public recount maps random indices through cumulative pattern frequencies and sums frequencies against the four-cell contrasts. It verifies all decision intervals including the paired method differences. It uses only NumPy and the result file. Neither customer images nor transcriptions are needed to check those arithmetic results. Verifying the original recognition still requires the inputs, weights and response files.
