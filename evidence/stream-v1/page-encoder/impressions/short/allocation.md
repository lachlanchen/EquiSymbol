# What the model can learn before it sees a stroke

The [four-symbol classifier](../mathematics.md) can rank every training picture. How closely can it reproduce how often each picture occurs? In a [calculation on the training histogram](rate.json), the 2,048 most frequent drawings made up 98.68% of the 43,878,584 observations. Of 48,348 distinct images available to the model, 30,364 never appeared as supervised targets in that smaller sample. Even perfect recognition of common letters would tell us little about many of those shapes.

## The cost of sharing a score

Fix any input. Let $p$ be its true positive distribution over images. The model has one free logit on each picture in a set $H$, with a shared group $T$ containing all remaining pictures. Let $r=p(T)$ and let $s=q(T)$ be the model's corresponding probability. Write $x_i=p_i/r$ and $y_i=q_i/s$ for $i\in T$. The exact decomposition is

$$
D(p\Vert q) =
\sum_{j\in H} p_j\log(p_j/q_j) + r\log(r/s)
+ rD(x\Vert y).
$$

To prove it, split each tail term $r x_i\log(r x_i / s y_i)$ into $r x_i\log(r/s)$ and $r x_i\log(x_i/y_i)$ and sum. The first two terms of the display together are a divergence over the individual entries and the single remaining group. The inequality $\log t\le t-1$ makes that divergence nonnegative. With the shared odds fixed, one achieves the lower bound by choosing $q_j=p_j$ for $j\in H$ and $s=r$. If the sum of exponentiated shared logits is $W$, use the free logits $\log p_j+\log W-\log r$. The new normalizer is exactly $W/r$. No two retained images change their relative odds.

Thus the best possible gain from isolating one additional image equals the old group mass times the binary divergence between its true and model shares of the group. High frequency alone is insufficient. For $p=(.70,.20,.10)$ and $q=(.70,.01,.29)$ freeing the most frequent image gains zero, whereas freeing the second gains 0.6184 bits. These are optima at a fixed input. A single affine row trained across many inputs need not achieve them all.

The [Lean source](../../../../../research/formal/StreamAllocation.lean) and [kernel audit](../../../theory/allocation.json) cover the ten statements including the bound, finite logits, isolating an additional image and the equalities for compiling the four affine rows. They use natural logarithms. Dividing the losses by $\log 2$ gives bits. Equality of the two linear expressions in real arithmetic does not imply bit equality at reduced precision.

## One distribution for the whole training sample

Following the [fixed calculation](rate.md), we added half an observation to every bin, giving an entropy of 7.0366 bits per picture. We removed the image input. Starting from uniform weights we multiplied each cell by the ratio of the desired to current marginal for its first coordinate, then repeated this for each remaining coordinate in turn. Each sweep adds terms to the shared logits. An update reduces divergence by exactly the divergence of the adjusted marginal, by the same decomposition. At exact agreement of all four marginals, the resulting law $q$ minimizes divergence over four-table scores. Indeed, for any other such law $v$, $\log(q_i/v_i)$ is a sum of coordinate functions plus a constant. Its expectation under $p$ then equals its expectation under $q$, giving $D(p\Vert v)-D(p\Vert q)=D(q\Vert v)\ge 0$.

| Additional bits per picture over the smoothed histogram | Before allocating rows | With direct rows, remaining odds fixed | With remaining odds refitted |
| --- | ---: | ---: | ---: |
| Four tables alone | 2.4430 | 2.4430 | 2.4430 |
| 2,048 random images | 2.4430 | 2.3458 | 2.2614 |
| 2,048 most frequent images | 2.4430 | 0.0975 | 0.0414 |

The common fit took 172 sweeps. The random and frequent residual groups took 181 and six sweeps respectively. All three maximum absolute marginal discrepancies were below $10^{-11}$. The numbers are attainable numerical rates on smoothed training counts. The uniform law costs an additional 8.5246 bits. The four tables put 48.22% of their mass on the most frequent set, against a smoothed target of 98.62%. Giving that set dedicated entries can recover most of the missing probability even with the other scores frozen. This finding motivates checking names and rare pictures separately when a trained classifier does receive the drawing.

[Numerical reconstruction](../../../../../research/measure_stream_base_rate.py) · [Training allocation](sources.json) · [Image-conditioned comparison](design.md)
