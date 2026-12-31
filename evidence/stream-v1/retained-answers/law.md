# The largest cost of silence

A passage can have more than one correct reply. Write \(d_i\) for the fraction lost on passage \(i\) when the new threshold replaces the old one. Include only passages with at least one correct answer to keep. For probabilities summing to one with \(0 \le p_i \le B\), every level \(t\) supplies an upper bound

\[
 \sum_i p_i d_i
 = t+\sum_i p_i(d_i-t)
 \le t + B \sum_i \max(d_i-t,0).
\]

Equality holds when all passages strictly above the level receive weight \(B\) and those strictly below it receive zero. The weight of a tie matters only for normalization.

Set \(B=2/n\). Sort costs in descending order and give each of the first \(\lfloor n/2\rfloor\) passages weight \(2/n\). For odd \(n\) give the next passage weight \(1/n\). Take the next passage's cost as the level. This distribution attains the bound and the level therefore minimizes it. The implementation checks the value at this level against the top-half sum with rational arithmetic. A second calculation uses a different ordering and explicit passage counts. A higher cutoff can never lower any withdrawal cost. The feasible cells form a prefix of the earlier [finite search](../paired-refusal/law.md). We maximize paired success on this prefix.

[Lean source](../../../research/formal/RetainedAnswers.lean) proves the decomposition, upper bound, equality under the two saturation conditions, resulting extremal comparison and monotonicity. Enumeration of capped distributions on small populations checks the implementation, including odd sizes and ties. Neither test makes calibration passages exchangeable with the next document.

[Kernel check](kernel.json) · [Study](protocol.md)
