# One unit for each shared picture string

[Design](design.md) · [Implementation](../../../../../radial/stream_landmarks.py) · [Lean statements](../../../../../research/formal/StreamLandmarks.lean) · [Kernel receipt](../../../theory/landmarks.json)

## Where should the mass go?

Fix a shared run of pictures with occurrence sets $I,J$, both nonempty. Choose an alignment law on the Cartesian product. If it has entries $w_{ij}$, its probability of choosing exactly the same pair in two independent draws is $\sum w_{ij}^2$. With $u=1/(|I||J|)$ the identity

$$
\sum_{ij} w_{ij}^2=u+\sum_{ij}(w_{ij}-u)^2
$$

shows that each exact alignment receiving $u$ is the **unique least concentrated assignment**. This optimizes the collision probability, not question accuracy. It also avoids any arbitrary preference among indistinguishable occurrences. In particular the destination marginal is $1/|I|$ and the mass-weighted coordinate of the source is the mean of the coordinates in $J$ divided by $|I|$. A mean can conceal two competing source positions.

## Which clues would a deletion interrupt?

Give each arriving occurrence $i$ a signed weight $w_i$ and a closed interval $[s_i,t_i]$. A contiguous removal of $[a,b]$ intersects it, misses it on the left, or misses it on the right. Consequently

$$
\sum_{[s_i,t_i]\cap[a,b]\ne\emptyset} w_i =
\sum_i w_i-\sum_{t_i<a}w_i-\sum_{b<s_i}w_i .
$$

These three totals are available from the field and the two sides of the proposed answer. Applying the formula to the occurrence marginal gives the expectation in the design. It never counts a run twice. It counts disruption of the randomly selected occurrence even when an unselected copy survives, and does not predict which strings will be formed by joining the two ends. The identity also applies to the position-weighted mass. The real-valued mapping $(m,u)\mapsto(m,u)/(1+m)$ is invertible for $m\ge0$. Floating-point storage can introduce additional error. The reader sees the two sets of features and learns its own score. No deletion is applied to the answer images.

For a fixed width, round each amount once to a multiple of $2^{-19}$ before accumulation. With $h$ intersecting starts, the error on the unscaled interrupted mass is at most $h\,2^{-20}$ by the triangle inequality. This counts only intersecting starts, as every other rounded deposit cancels exactly. Five equal shares of one unit become $5\times104858=524290$ at scale $524288$. An individual prefix holds at most $960\times 2^{19}$ in magnitude and fits a signed 32-bit integer. The rational multiply before division uses 64 bits.

## Implementation cost

At width one group exact image addresses. To double the width, sort pairs of class numbers of adjacent halves. Class zero represents an absent or inadmissible run. Nonzero classes are equal precisely when both earlier classes agree. With field-exterior and erased runs removed, the next grouping is exact even across overlapping repeats. Scatter the two occurrence counts and the two sums of coordinates by class. This takes one sort and a constant number of arrays of length $n$ for each of $K=5$ widths. Prefix sums at starts and ends supply all fixed windows. With a comparison sort this is $O(Kn\log n)$ operations and $O(Kn)$ extra storage, excluding the unchanged attention network.

The [tests](../../../../../tests/test_stream_landmarks.py) independently enumerate strings, rational pair weights, two-sided windows and every nonempty deletion from 32 short strings. They include long repeats, erasures, boundary crossings, noncontiguous address labels, both projections' gradients and initial score equality. Lean checks the probability, geometry, error and capacity identities. The tensor code, sorting implementation and trained reader are outside that proof.
