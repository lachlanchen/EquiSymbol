# What a small index can certify

A copy of a drawing and a decision about its identity require different evidence. Two characters may have indistinguishable images at the measured resolution. If their reference pixels lead to equal scores, no amount of precision in the returned pixels establishes which one the author intended. The [matcher](../../../../../radial/ilm/alphabet.py) therefore keeps the original, the proposed reference and the comparison score separate.

The [Lean statements](../../../../../research/formal/ImpressionRank.lean) were checked individually with Lean 4.12 and Mathlib. The [axiom output](axioms.txt) is for this file alone. The arguments below distinguish these statements from properties of the software.

## One score per address

Let $z$ be the normalized vector of an observation. Let $v_{it}$ be view $t$ at address $i$. Compare addresses by

$$s_i = \max_{t\ \mathrm{present}}\langle z,v_{it}\rangle.$$

Take the first maximizing address, then the first maximizing view at that address. Compute the runner-up only after removing **every** view at the first address. Otherwise two good examples of the right answer can make a clear decision look ambiguous. Duplicating any view leaves all address scores unchanged. A new view can improve its own address and hence can harm a query about another address.

Partition addresses into consecutive blocks and retain each block's first two addresses in score order, preferring smaller addresses on ties. Any omitted address has two predecessors from its block and therefore cannot be in the global first two. This justifies comparing the finalists instead of saving the entire score array. Block order and the within-block tie convention matter. Identical measured images in the reference share one embedding computation across all views.

## Integer scores and changes of winner

Encode each coordinate by clamping to $[-1,1]$, multiplying by 127 in binary32, rounding to nearest even, and storing a signed byte. Integer products and any partial sum of 128 products are bounded in magnitude by $128\cdot127^2 = 2{,}064{,}512 < 2^{24}$, as proved in **byte_dot**. A binary32 multiplier and accumulator can represent every integer in that range exactly. The stored bytes can therefore be widened before multiplication. The score used outside the ranking is the integer divided by $127^2$. The bound concerns the products of **already rounded** coordinates. It does not prove that the embedding or the first rounding is exact. Backend arithmetic is checked separately by a scalar-integer replay.

For exact vectors $z,v$ and decoded vectors $a,b$, one possible error radius for each view is

$$e=\|a-z\|_2\,\|b\|_2+\|z\|_2\,\|b-v\|_2.$$

Expand the inner-product difference along the two changes and use Cauchy–Schwarz. The largest radius over the views remains valid for their maximum. Add the arithmetic error of any other score used as a comparator. If the compact score $q_i$ satisfies $q_i-q_j>e_i+e_j$ for every other address $j$, **safe** gives $s_j<s_i$. This is a sufficient criterion. The deployed compact path does not store a second exact index to calculate these radii. We measure changes against that index separately.

## A missing character

Pool $N=n+1$ absent observations. Pretend each in turn is the new one. Having a score strictly above the $k$th smallest of the other $n$ implies at least $k$ pooled scores strictly below it. If there are any accepted observations, consider one of smallest accepted score. Those $k$ lower scores must all come from rejected observations. Hence the accepted set contains at most $N-k$ observations. If $k=N$, use an infinite threshold. Ties cannot enlarge the count.

**tail** and **twentieth** prove this count, including an arbitrary additional rejection rule such as a minimum separation from the runner-up. For $k=\lceil.95N\rceil$, a uniformly withheld index has acceptance probability at most one in twenty. Exchangeability of the calibration and next absent observation suffices for this interpretation when the same scoring rule is used throughout. Two thresholds on the same sample offer no guarantee of a product of error rates. Calibration on one font and use on a different font need not be exchangeable. The [test](protocol.md) measures that shift directly. The rank argument says nothing about the correctness of accepted present characters.
