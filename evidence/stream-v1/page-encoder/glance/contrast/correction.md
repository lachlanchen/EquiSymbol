# A control whose influence is bounded

Suppose a fair coin picks a channel. One shows a question and its passage. One shows a blank question of the same dimensions and the same passage. Draw an answer location from the selected channel. At a particular address the posterior probability of having seen the question is \(p/(p+q)\), where \(p\) and \(q\) are the two channel probabilities. Weight each intact draw by this posterior. Conditioning on its acceptance yields

\[
 a_i=\frac{p_i^2}{p_i+q_i},\qquad P_i=\frac{a_i}{Z},\qquad Z=\sum_i a_i.
\]

The units are whole legal visual intervals. We do not pool one left boundary from an interval with a right boundary from another.

## What a large change costs

For \(p_i>0\) and \(q_i\ge 0\),

\[
 4a_i=3p_i-q_i+\frac{(p_i-q_i)^2}{p_i+q_i}.
\]

Sum over the common support. Since both channels have total mass one, \(4Z=2+\Delta(p,q)\), with triangular discrimination
\(\Delta(p,q)=\sum_i(p_i-q_i)^2/(p_i+q_i)\).
Hence \(1/2\le Z\le1\), using \(a_i\le p_i\) for the upper bound. No output probability can grow by more than a factor of two. When the two channels agree the complete distribution stays the same. By contrast a vanishing control probability can give a rare location unbounded relative influence in a ratio rule.

The posterior is about the coin. A correct answer could be obvious in the passage alone, in which case this weighting can hurt. Neither the identity nor the bound demonstrates a gain in reading.

## When one pass suffices for the mode

For the leading intact location \(j\), the smallest possible score is \(p_j^2/(p_j+1)\). Every rival has score at most its original probability. Consequently

\[
 \frac{p_j^2}{p_j+1}>\max_{k\ne j} p_k
\]

guarantees that \(j\) wins uniquely for every control distribution. For the converse, assign all the control mass to \(j\). Each other location attains its upper bound at precisely the same time as \(j\) attains its lower bound. Thus the strict test is sharp over all probability laws including point masses. Equality may leave a tie. It does not guarantee that a specific erased model can reach the worst case. The [implementation](../../../../../radial/stream_contrast.py) leaves a floating-point margin and checks each claimed early decision against the actual control. The [Lean proof](../../../../../research/formal/StreamContrast.lean) concerns exact real arithmetic. The [kernel record](../../../theory/contrast.json) lists the nine audited claims.

For example, an intact distribution of (0.6, 0.4) gives the first address higher probability. Against (0.9999, 0.0001) the first score is about 0.225 and the second about 0.400. The order reverses. For (0.9, 0.1), even the worst first score exceeds 0.426, so it cannot reverse. The [rational check](../../../../../tests/test_stream_contrast.py) verifies winners on 4,096 pairs of small distributions and tests ties, extreme logits, invalid shapes and support mismatches.
