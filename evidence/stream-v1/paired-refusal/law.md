# Learning when to return an empty strip

Take the same passage twice. On one question the reader should return a particular passage interval. On the other it should return nothing. Let \(p\) and \(n\) be its scores for proposing an answer on those two questions. A score equal to the cutoff passes. Put \(w=0\) when the model has already selected the wrong interval. Otherwise give each pair weight one divided by the number of mixed passages and by the number of pairs on its own passage.

The pair contributes \(w\,1\{n<t\le p\}\) at threshold \(t\). If \(n\ge p\) the contribution is zero at all thresholds. Otherwise it is exactly
\[
w\,1\{n<t\} - w\,1\{p<t\}.
\]
This gives an exact sweep. At each score, apply all the starts and stops together **after** evaluating that location. Ties between scores never give an extra region. The implementation accumulates fractions of integers. Scores enter only through comparisons.

[PairedRefusal.lean](../../../research/formal/PairedRefusal.lean) proves the interval identity and the formula for the whole sample. It proves that two cutoffs on the same side of each score give equal reward. Its optimality result assumes a set containing a representative of every attainable decision pattern with at least one surviving positive example. The old cutoff and one point after each distinct score up to the next score meet this condition. Beyond the last score the objective is zero. The chosen point is the midpoint rounded to binary64, or the right endpoint if needed. For each script [the implementation](../../../research/paired_refusal/policy.py) checks every region again by multiplying counts of retained hits and refusals within each passage. It keeps the first maximum.

Raising the cutoff can only delete a response. The final theorem proves this for any response type. A retained response can therefore reuse its original action, selected cells and rendered packet. Neither the result nor the finite search protects accuracy on another population. [Kernel receipt](kernel.json) · [Protocol](protocol.md)
