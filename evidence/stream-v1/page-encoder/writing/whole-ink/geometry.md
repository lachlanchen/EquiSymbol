# Equal prior mass for unequal groups of images

A frequent picture can have its own branch. A rare picture may share one with 255 other shapes. Giving both branches the same prior probability would favor the frequent picture by a factor of 256 before the first visual observation. This is an effect of the representation itself.

Let \(b_j\) be the number of **distinct physical pictures** in branch \(j\). With uniform within-branch probabilities, the only way to give every one of \(N\) pictures mass \(1/N\) is to give the branch mass \(b_j/N\). More generally, suppose the network gives branch \(j\) a score \(s_j\) and its pictures scores \(t_{jk}\). Define

\[
P(j,k)=\frac{e^{s_j}}{\sum_i b_i e^{s_i}}
\frac{e^{t_{jk}}}{b_j^{-1}\sum_{u=1}^{b_j}e^{t_{ju}}}.
\]

Summing over a branch gives the size-adjusted softmax. At a zero hidden state all unadjusted scores vanish, so each physical picture has probability \(1/N\), even in a short last branch. Photographically identical marks occupy one address regardless of how many names they have. This is conditional on the decision to draw. It says nothing about the frequency with which the trained language model will select a particular mark.

## Which symmetry survives?

At each local choice, take the dot product of the score vector with a standard basis vector minus the mean vector. This subtracts the same value from all scores. Softmax and the order of the alternatives are unchanged. Distinct directions have squared separation two. The local geometry costs no extra learned coordinates. In contrast, the scores in different branches share a low-rank projection and a modulator. These can learn different distributions. Equal separation inside each decision does not imply one global equidistant embedding of all pictures.

## Search and rounding

Choosing the largest branch can fail. Two pictures sharing a mass of 0.6 equally each lose to a singleton of mass 0.4. Instead, begin with the best singleton and exclude only branches whose entire probability is strictly less. This keeps every possible maximizer including all ties. The worst case still visits all branches.

The [implementation](../../../../../radial/stream_whole_ink.py) compares a branch maximum with the singleton on the common scale of unnormalized log scores. Subtract the largest local logit before exponentiation. A flat local vector then gives an average exponential of exactly one, even for a truncated branch. Apply the computed parent upper bound to the resulting maximum so the same inequality holds for the exhaustive and restricted floating-point comparisons. Ties take the earliest picture. The [tests](../../../../../tests/test_stream_whole_ink.py) compare the complete and restricted searches.

The [Lean source](../../../../../research/formal/StreamWholeInk.lean) and its [kernel record](../../../theory/whole_ink.json) cover finite sums, uniformity and its converse, real-valued bounds on search, the local geometry and the integer budget. This proof does not certify a GPU kernel. The [training comparison](design.md) measures the combined change of loss, alphabet and sharing. A gain cannot be attributed to centering the scores, which preserves the conditional distribution exactly.
