# How far can reading the original move the decision?

[Formal statement](../../../research/formal/ReturnOriginal.lean) · [Replay with Lean 4.12 and mathlib](proof.json) · [Experiment](protocol.md)

A line of writing is sometimes easy to read and yet belongs to the wrong part of the photograph. A crop comparator with unbounded influence can move an answer across the page on the basis of one such match. Here we price a second observation so that its influence is bounded even at infinite confidence.

## An observation with two possible sources

Suppose exactly one site is relevant. Write $w_i>0$ for its earlier weight. If every site $j$ produces a reading with density $f_j$ in the background and $g_j$ at the correct site, the new weights are proportional to

$$w_i g_i \prod_{j\ne i}f_j = \left(\prod_j f_j\right)w_i\frac{g_i}{f_i}.$$

The product cancels from the normalised law. A similar cancellation occurs when a single bound molecule can occupy one of several sites. A local free energy change at one site multiplies its Boltzmann weight. It need not modify all the other energies. This elementary model of [competition for occupancy](https://courses.cs.duke.edu/spring13/compsci662/pdf/bintu.2005a.pdf) suggests a useful factorisation. Real crops can overlap. A spelling was produced from the same photograph. Neither independence nor exact calibration should be assumed here.

For a local comparison with positive densities $a,b$ and odds $x=a/b$, allow the two density labels to be exchanged with probability $1/(k+1)$, with $k\geq1$. The new ratio is

$$T_k(x)=\frac{k a+b}{a+k b}=\frac{kx+1}{x+k}.$$

It is monotone, takes 1 to 1, and exchanging the two alternatives inverts it. Multiplication by $T_k$ corresponds to adding $\log T_k$ to the initial log score. This is the response of a binary channel, with no fitted normalisation across the current photograph. In bias coordinates $b(x)=(x-1)/(x+1)$, the channel simply multiplies $b(x)$ by $b(k)$. Applying another such channel gives $T_h(T_k(x))=T_{(hk+1)/(h+k)}(x)$. The ratio and contraction statements apply to this ideal mixture. In the experiment the input is a learned similarity score, not an observed physical density.

## Sharp sensitivity

The weights change by factors between $1/k$ and $k$. For an event with earlier mass $p$, let $a$ and $b$ now denote mean multipliers inside and outside the event. Its new mass is

$$p'=\frac{pa}{pa+(1-p)b}\leq\frac{pk}{pk+(1-p)/k}.$$

Consequently $p'-p\leq (k-1)/(k+1)$. After clearing the positive denominators the slack reduces to the nonnegative quantity $(k-1)((k+1)p-1)^2$. The bound is attained at $p=1/(k+1)$ with extreme multipliers, and approached with strictly positive finite odds. Applying it to the complement also bounds a decrease. In particular this is a sharp bound on total variation when only the multiplier interval is known. It is not a guarantee of a small change. The experiment uses $k=9$, for which a shift of 0.8 is possible.

## Exact stopping

Take the earlier source index at equal scores. If the best read location is $i$ with score $u$, and site $j$ could finish anywhere in $[l_j,h_j]$, the current site is guaranteed to beat it precisely when $h_j<u$ or when $h_j=u$ and $i\leq j$. Necessity follows by setting the unobserved score to $h_j$. Sufficiency follows by order. This is sharp for the information in the interval, even if a particular neural model cannot reach every endpoint.

Here $h_j$ is the first log score plus $\log k$. The best first score already excludes every site more than $2\log k$ below it. Scanning in descending order of first score, we can stop at a whole suffix when its largest upper bound is strictly below the best observed complete score. The implementation may read additional regions in the same batch and treats equality conservatively. The formal statement concerns real scores and a stated upper bound. Floating point inference uses a clipped, finite correction, the identical rounded addition for the bound, and a separate comparison against full expansion on the first photos.

The 23 checked statements use only the standard Lean axioms listed in the [receipt](proof.json). They prove neither that the network learns the visual density ratio nor that pointing to a word makes an answer true.
