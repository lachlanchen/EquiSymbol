# Deciding how much ink to draw

The model can put a stroke where a retrieval system has no picture to return. A darker output, however, may cover more true ink simply by covering more of the page. Dice overlap charges for the area of the prediction. It also gives a different effective reward to a thin drawing and a thick one.

Let \(Y\) be the uncertain reference foreground given the photograph, and propose a set \(A\) of exactly \(k\) pixels. Expanding the intersection gives

\[
\mathbb E\left[\frac{2|A\cap Y|}{k+|Y|}\right]
 = \sum_{i\in A}\mathbb E\left[\frac{2\,\mathbf 1\{i\in Y\}}{k+|Y|}\right].
\]

For this value of \(k\), choose the \(k\) largest terms, breaking boundary ties in any order. The result holds even if neighbouring pixels always fire together. It yields a search over possible output areas when the joint law of inclusion and reference size is available. This is the finite image application of [Dembczyński et al., An Exact Algorithm for F-Measure Maximization](https://proceedings.neurips.cc/paper/2011/hash/71ad16ad2c4d81f348082ff6c4b20768-Abstract.html).

Why is a marginal ink probability insufficient? A reference has probability 0.6 of occupying a particular ten-pixel set and probability 0.4 of occupying a disjoint single dot. When only one pixel may be returned, a pixel in the large set earns \(1.2/11\) expected Dice. Drawing the dot earns \(0.4\). The more likely pixel loses.

The [Lean result](../../../research/formal/StreamStroke.lean) proves the expansion and the fixed-area comparison with a single cutoff for the area-weighted scores. It also proves the zero and exact-output cases. The [audit](../theory/stroke.json) checks the five declarations. The [registered estimator](plan.md) has a different operating rule. It learns coarse and detailed ink, pays a training penalty for getting the total area wrong and selects a single threshold on development bones. Its pixel scores have no guarantee of representing the joint law. A model that learns the dependence on area would require a separate comparison.
