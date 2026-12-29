# Where is a printed letter?

A mark near a lattice boundary can be easy to name yet difficult to place at one designated tick. Instead of fitting the named event at a prescribed location, train the camera on the probability of reading it exactly once in a small region. [OpticalReflow.lean](../../../research/formal/OpticalReflow.lean) gives the identities below. The [Lean 4.12 check](kernel.json) covers ten declarations.

For each printed centre \(i\) take its own bin and its immediate neighbours when strictly nearer to that bin than to any other occupied bin. A tie leaves the site in the background. Each centre belongs to its own region \(R_i\). No site belongs to two. Let \(a_j>0\) be the **odds** of an event at site \(j\) and let \(q_{ij}\) be the conditional probability that it names the right mark and passes the geometry check. A failed name is still an event. All hits are conditionally independent across sites given the visual field.

One hit at \(x\) in a region, with all other sites quiet, has probability

\[
\frac{a_x q_{ix}}{1+a_x}\prod_{j\in R_i\setminus\{x\}}\frac{1}{1+a_j}
= a_x q_{ix} \prod_{j\in R_i}\frac{1}{1+a_j}.
\]

Different placements are disjoint. The sum over physical placements of the entire line factors, including sites \(B\) that belong to no mark. With \(J=B\cup\bigcup_i R_i\),

\[
P=\prod_{j\in J}(1+a_j)^{-1}
   \prod_i\sum_{j\in R_i}a_j q_{ij}.
\]

The kernel proof separates injectivity of layouts from this finite product identity. With fixed conditional name scores, the derivative of \(-\log P\) in a site logit is its prior hit probability minus its responsibility within the region. With \(r\) the sum of competing weighted odds and \(q\) its own name probability, the derivative is

\[
\frac{a}{1+a}-\frac{a q}{a q+r}=
\frac{a(r-q)}{(1+a)(a q+r)}.
\]

For positive \(a,q\) the sign depends only on whether \(q\) exceeds \(r\). The preferred address can move as its neighbours learn to see. A larger allowed region already raises the probability for fixed logits, so a lower training cost alone cannot establish better recognition.

The [numerical tests](../../../tests/test_reflow_law.py) also enumerate all occupied subsets of lattices of length 1–10, compare with direct placement probabilities and derivatives, check the gap law and recover the single-site binary loss. On 768 real training marks the [preflight](preflight.json) found differences below \(2\times10^{-7}\) nats per mark between a direct product calculation with double-precision probabilities and the single-precision log loss. This is a check on one batch. The kernel proves the mathematics, without a claim about a floating point compiler, segmentation or downstream quality.
