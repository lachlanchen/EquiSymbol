# What an extra measurement can cost

The four samples 0011 and 0101 have the same average intensity and one versus three colour transitions. A test of the original raster can use information erased by averaging. The example concerns a box average. It does not assert an exact collision of the learned sensor.

The [veto](design.md) can remove a proposed single sign. It has no way to add one. This makes the incremental loss on genuine individual signs a useful quantity to bound. Let $S$ be any collection of $n+1$ labelled positions with scores $x_i$. Ties are allowed. Consider leaving out each position in turn. For held index $i$, suppose at least $k$ of the other scores are at most the cutoff $c_i$. If a previous classifier accepts $i$ and $x_i>c_i$, at least $k$ scores in $S$ must be strictly smaller than $x_i$.

At most $n+1-k$ positions satisfy the latter condition. If any do, pick one with the smallest such score. All the $k$ lower positions are outside the set. This counting argument is independent of how the previous classifier proposed its signs. Taking the maximum of the four group cutoffs preserves the rank condition in each group.

With $k=\min(n,\lceil 199(n+1)/200\rceil)$ the fraction of indices lost is at most $\max(1/(n+1),1/200)$. For a uniformly random held index this is also a probability bound. When $n<199$, capping the rank at the largest available observation does **not** give the nominal 0.5% guarantee.

Exchangeability between calibration and future inputs would be needed to interpret this as a sampling bound. A reused calibration split and previously unseen printing or damage patterns do not establish it. The result covers extra rejection of genuine single signs. The chance of mistaking a page for one sign must be measured separately.

[Lean source](../../../../../../research/formal/StreamCrossing.lean) · [Five checked statements](../../../../theory/crossings.json) · [Pixel-level tests](../../../../../../tests/test_stream_ink_crossings.py)
